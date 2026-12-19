//! Bounded, streaming MP4 delivery via FFmpeg (`h264_nvenc` or `libx264`).
//!
//! Renders frames sequentially through [`RenderEngine`] and streams raw RGBA8
//! frames over a bounded channel (`depth = 3`) to a background writer thread
//! piping into `ffmpeg`, keeping memory usage bounded regardless of video length.

use crate::audio::{mix_audio_clips, write_wav_f32_stereo};
use crate::capture::CaptureSlot;
use crate::executor::RenderEngine;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sheaf_graph::{Graph, NodeId};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Video codec backend used for MP4 export. No silent hardware-to-CPU fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum VideoEncoderKind {
    #[default]
    Nvenc,
    Libx264,
}

impl VideoEncoderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvenc => "h264_nvenc",
            Self::Libx264 => "libx264",
        }
    }
}

/// Configuration for [`export_mp4`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub start: u64,
    /// Simulate earlier feedback frames before encoding the requested range.
    pub replay: bool,
    /// Exclusive end frame. If `None`, exports through the scene duration.
    pub end: Option<u64>,
    pub encoder: VideoEncoderKind,
    pub overwrite: bool,
    /// Quality parameter (`-cq` for NVENC, `-crf` for libx264).
    pub crf_or_cq: u8,
    pub audio: Option<PathBuf>,
    pub ffmpeg: PathBuf,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            start: 0,
            replay: false,
            end: None,
            encoder: VideoEncoderKind::Nvenc,
            overwrite: false,
            crf_or_cq: 18,
            audio: None,
            ffmpeg: PathBuf::from("ffmpeg"),
        }
    }
}

/// Summary telemetry returned upon successful MP4 export.
#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    pub frames: u64,
    pub size: [u32; 2],
    pub fps: String,
    pub encoder: String,
    pub elapsed_secs: f64,
    pub effective_fps: f64,
}

/// Renders `[start, end)` from `graph` and streams frames into an H.264 MP4 via `ffmpeg`.
pub fn export_mp4(
    engine: &mut RenderEngine,
    graph: &Graph,
    base_dir: &Path,
    output: &Path,
    inspect_node: Option<&NodeId>,
    options: &ExportOptions,
) -> Result<ExportReport> {
    let size = [graph.scene.width, graph.scene.height];
    ensure!(
        size[0] > 0 && size[1] > 0 && size[0].is_multiple_of(2) && size[1].is_multiple_of(2),
        "H.264 MP4 export requires positive even dimensions, got {}x{}",
        size[0],
        size[1]
    );
    ensure!(
        output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4")),
        "video output `{}` must use the .mp4 extension",
        output.display()
    );
    if output.exists() && !options.overwrite {
        anyhow::bail!(
            "output `{}` already exists; pass --overwrite to replace it",
            output.display()
        );
    }

    let total_frames = graph.scene.fps.frame_count(graph.scene.duration)?;
    let end = options.end.unwrap_or(total_frames).min(total_frames);
    ensure!(
        options.start < end,
        "export range [{}, {}) is empty or exceeds scene frames (0..{total_frames})",
        options.start,
        end
    );
    let frame_count = end - options.start;
    let prepared = engine.prepare(graph, base_dir, inspect_node)?;
    if options.replay {
        engine.replay_before(&prepared, options.start, 1.0)?;
    } else {
        engine.reset_feedback();
    }

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent directory {}", parent.display()))?;
    }

    let temp_output = temp_path_for(output);
    let mut mixed_wav_temp: Option<PathBuf> = None;
    let mut effective_options = options.clone();
    if effective_options.audio.is_none() && !graph.audio.is_empty() {
        let start_sec = graph.scene.fps.sample(options.start).seconds();
        let dur_sec = (frame_count as f64) / graph.scene.fps.as_f64();
        let mixed = mix_audio_clips(&graph.audio, base_dir, start_sec, dur_sec, 48_000)?;
        let wav_path = output.with_file_name(format!(".sheaf_mix_{}.wav", std::process::id()));
        write_wav_f32_stereo(&wav_path, mixed.sample_rate, &mixed.stereo)?;
        effective_options.audio = Some(wav_path.clone());
        mixed_wav_temp = Some(wav_path);
    }

    let mut process =
        FfmpegProcess::spawn(&temp_output, size, graph.scene.fps, &effective_options)?;
    let stdin = process.stdin.take().context("ffmpeg stdin missing")?;

    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(3);
    let writer_handle: JoinHandle<Result<()>> = thread::spawn(move || {
        let mut stdin = stdin;
        for frame_bytes in rx {
            stdin
                .write_all(&frame_bytes)
                .context("write raw RGBA frame to ffmpeg stdin")?;
        }
        drop(stdin);
        Ok(())
    });

    let started = Instant::now();
    let mut capture = CaptureSlot::default();
    let mut render_err: Option<anyhow::Error> = None;

    for frame in options.start..end {
        let sample = graph.scene.fps.sample(frame);
        match engine
            .render_prepared(&prepared, sample, 1.0)
            .and_then(|res| {
                capture.read_rgba8(&engine.device, &engine.queue, &res.texture, res.size)
            }) {
            Ok(pixels) => {
                if tx.send(pixels).is_err() {
                    render_err = Some(anyhow::anyhow!(
                        "ffmpeg writer closed pipe early (check ffmpeg stderr above)"
                    ));
                    break;
                }
            }
            Err(err) => {
                render_err = Some(err);
                break;
            }
        }
    }

    drop(tx);
    let writer_res = writer_handle
        .join()
        .map_err(|_| anyhow::anyhow!("ffmpeg writer thread panicked"))?;

    if let Some(err) = render_err {
        let _ = process.abort();
        let _ = std::fs::remove_file(&temp_output);
        if let Some(wav) = &mixed_wav_temp {
            let _ = std::fs::remove_file(wav);
        }
        return Err(err);
    }
    if let Err(err) = writer_res {
        let _ = process.abort();
        let _ = std::fs::remove_file(&temp_output);
        if let Some(wav) = &mixed_wav_temp {
            let _ = std::fs::remove_file(wav);
        }
        return Err(err);
    }

    let commit_res = process.wait_and_commit(&temp_output, output, options.encoder);
    if let Some(wav) = &mixed_wav_temp {
        let _ = std::fs::remove_file(wav);
    }
    commit_res?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    let effective_fps = if elapsed_secs > 0.0 {
        frame_count as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(ExportReport {
        frames: frame_count,
        size,
        fps: graph.scene.fps.to_string(),
        encoder: options.encoder.as_str().to_string(),
        elapsed_secs,
        effective_fps,
    })
}

fn temp_path_for(output: &Path) -> PathBuf {
    let pid = std::process::id();
    let name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.mp4");
    output.with_file_name(format!(".{name}.{pid}.tmp.mp4"))
}

struct FfmpegProcess {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl FfmpegProcess {
    fn spawn(
        temp_output: &Path,
        size: [u32; 2],
        fps: sheaf_graph::FrameRate,
        options: &ExportOptions,
    ) -> Result<Self> {
        let mut cmd = Command::new(&options.ffmpeg);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
        ])
        .arg(format!("{}x{}", size[0], size[1]))
        .arg("-framerate")
        .arg(fps.to_string())
        .args(["-i", "pipe:0"]);

        if let Some(audio_path) = &options.audio {
            cmd.arg("-i").arg(audio_path);
        }

        cmd.args(["-map", "0:v:0"]);
        if options.audio.is_some() {
            cmd.args(["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]);
        } else {
            cmd.arg("-an");
        }

        let vf = match options.encoder {
            VideoEncoderKind::Nvenc => {
                "scale=out_color_matrix=bt709:out_range=tv,format=nv12,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709"
            }
            VideoEncoderKind::Libx264 => {
                "scale=out_color_matrix=bt709:out_range=tv,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709"
            }
        };
        cmd.args(["-vf", vf]);
        cmd.args(["-c:v", options.encoder.as_str()]);

        match options.encoder {
            VideoEncoderKind::Nvenc => {
                cmd.args([
                    "-pix_fmt", "nv12", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq",
                ])
                .arg(options.crf_or_cq.to_string())
                .args(["-b:v", "0"]);
            }
            VideoEncoderKind::Libx264 => {
                cmd.args(["-pix_fmt", "yuv420p", "-preset", "medium", "-crf"])
                    .arg(options.crf_or_cq.to_string());
            }
        }

        cmd.args([
            "-movflags",
            "+faststart",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-colorspace",
            "bt709",
        ])
        .arg(temp_output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "spawn ffmpeg ({}) using `{}`",
                options.encoder.as_str(),
                options.ffmpeg.display()
            )
        })?;
        let stdin = child.stdin.take();
        Ok(Self { child, stdin })
    }

    fn wait_and_commit(
        mut self,
        temp_output: &Path,
        final_output: &Path,
        encoder: VideoEncoderKind,
    ) -> Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait().context("wait for ffmpeg exit")?;
        if !status.success() {
            let _ = std::fs::remove_file(temp_output);
            anyhow::bail!(
                "ffmpeg failed using {} ({status}); encoder fallback is disabled",
                encoder.as_str()
            );
        }
        std::fs::rename(temp_output, final_output).with_context(|| {
            format!(
                "publish exported MP4 from {} to {}",
                temp_output.display(),
                final_output.display()
            )
        })?;
        Ok(())
    }

    fn abort(&mut self) -> Result<()> {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }
}
