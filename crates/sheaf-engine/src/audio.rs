//! Audio decoding, timeline clip mixing, FFT spectral analysis, feature tracks, and live VJ input analysis.

use anyhow::{Context, Result, bail, ensure};
use sheaf_graph::{AudioClip, SampledTrack, Track, TrackId, TrackKind};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub const FFT_SIZE: usize = 1024;
pub const FFT_TEX_WIDTH: u32 = 256;
pub const FFT_TEX_HEIGHT: u32 = 2;

/// Decoded audio buffer in `f32` PCM (`[-1.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub mono: Vec<f32>,
    pub stereo: Vec<f32>,
}

/// Decodes a `.wav` file purely in Rust, falling back to `ffmpeg` for MP3/FLAC/OGG/M4A.
pub fn decode_audio_file(path: &Path) -> Result<DecodedAudio> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "wav" {
        let mut bytes = Vec::new();
        File::open(path)
            .with_context(|| format!("open audio file {}", path.display()))?
            .read_to_end(&mut bytes)
            .with_context(|| format!("read audio file {}", path.display()))?;
        return decode_wav_bytes(&bytes).with_context(|| format!("parse WAV {}", path.display()));
    }

    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-ac", "2", "-ar", "48000", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("spawn ffmpeg to decode {}", path.display()))?;
    ensure!(
        out.status.success(),
        "ffmpeg failed decoding `{}`: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );

    let mut stereo = Vec::with_capacity(out.stdout.len() / 4);
    for chunk in out.stdout.as_chunks::<4>().0 {
        stereo.push(f32::from_le_bytes(*chunk));
    }
    let frames = stereo.len() / 2;
    let mut mono = Vec::with_capacity(frames);
    for i in 0..frames {
        mono.push(0.5 * (stereo[i * 2] + stereo[i * 2 + 1]));
    }
    Ok(DecodedAudio {
        sample_rate: 48_000,
        channels: 2,
        mono,
        stereo,
    })
}

pub fn decode_wav_bytes(data: &[u8]) -> Result<DecodedAudio> {
    ensure!(data.len() >= 12, "WAV file too short");
    ensure!(
        &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE",
        "missing RIFF/WAVE header"
    );

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(data.len());
        let chunk = &data[pos..end];
        match id {
            b"fmt " if chunk.len() >= 16 => {
                audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
                channels = u16::from_le_bytes([chunk[2], chunk[3]]);
                sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
                if audio_format == 0xFFFE && chunk.len() >= 26 {
                    audio_format = u16::from_le_bytes([chunk[24], chunk[25]]);
                }
            }
            b"data" => {
                data_slice = Some(chunk);
            }
            _ => {}
        }
        pos = end + (size & 1);
    }

    ensure!(
        channels >= 1 && sample_rate >= 1,
        "missing or invalid WAV fmt chunk"
    );
    let raw = data_slice.context("missing WAV data chunk")?;
    let bytes_per_sample = (bits_per_sample as usize / 8).max(1);
    let ch = usize::from(channels);
    let frame_bytes = bytes_per_sample * ch;
    let total_frames = raw.len() / frame_bytes;

    let mut interleaved = Vec::with_capacity(total_frames * ch);
    match (audio_format, bits_per_sample) {
        (1, 8) => {
            for &b in &raw[..total_frames * ch] {
                interleaved.push((f32::from(b) - 128.0) / 128.0);
            }
        }
        (1, 16) => {
            for s in raw[..total_frames * ch * 2].as_chunks::<2>().0 {
                interleaved.push(f32::from(i16::from_le_bytes(*s)) / 32768.0);
            }
        }
        (1, 24) => {
            for s in raw[..total_frames * ch * 3].as_chunks::<3>().0 {
                let sign = if s[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                let val = i32::from_le_bytes([s[0], s[1], s[2], sign]);
                interleaved.push(val as f32 / 8_388_608.0);
            }
        }
        (1, 32) => {
            for s in raw[..total_frames * ch * 4].as_chunks::<4>().0 {
                let val = i32::from_le_bytes(*s);
                interleaved.push((val as f64 / 2_147_483_648.0) as f32);
            }
        }
        (3, 32) => {
            for s in raw[..total_frames * ch * 4].as_chunks::<4>().0 {
                interleaved.push(f32::from_le_bytes(*s));
            }
        }
        _ => bail!("unsupported WAV format tag {audio_format} with {bits_per_sample} bits/sample"),
    }

    let mut mono = Vec::with_capacity(total_frames);
    let mut stereo = Vec::with_capacity(total_frames * 2);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / ch as f32);
        if ch == 1 {
            stereo.push(frame[0]);
            stereo.push(frame[0]);
        } else {
            stereo.push(frame[0]);
            stereo.push(frame[1]);
        }
    }

    Ok(DecodedAudio {
        sample_rate,
        channels,
        mono,
        stereo,
    })
}

/// Writes interleaved stereo `f32` PCM (`[-1, 1]`) as a 16-bit signed PCM RIFF `.wav`.
pub fn write_wav_f32_stereo(path: &Path, sample_rate: u32, stereo: &[f32]) -> Result<()> {
    let data_bytes = (stereo.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2 * 2;

    let file = File::create(path).with_context(|| format!("create WAV {}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&2u16.to_le_bytes())?; // stereo
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&4u16.to_le_bytes())?; // block align
    w.write_all(&16u16.to_le_bytes())?; // bits per sample
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for &s in stereo {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

/// Mixes `clips` into a single stereo buffer over `[start_sec, start_sec + duration_sec)`.
pub fn mix_audio_clips(
    clips: &[AudioClip],
    base_dir: &Path,
    start_sec: f64,
    duration_sec: f64,
    sample_rate: u32,
) -> Result<DecodedAudio> {
    let out_frames = ((duration_sec.max(0.01) * f64::from(sample_rate)).ceil() as usize).max(1);
    let mut stereo = vec![0.0_f32; out_frames * 2];
    let mut decoded_cache: HashMap<String, DecodedAudio> = HashMap::new();

    for clip in clips {
        if !decoded_cache.contains_key(&clip.path) {
            let full = base_dir.join(&clip.path);
            let dec = decode_audio_file(&full)?;
            decoded_cache.insert(clip.path.clone(), dec);
        }
        let src = &decoded_cache[&clip.path];
        let src_frames = src.stereo.len() / 2;
        if src_frames == 0 {
            continue;
        }
        let rate_ratio = f64::from(src.sample_rate) / f64::from(sample_rate);
        for i in 0..out_frames {
            let scene_t = start_sec + (i as f64) / f64::from(sample_rate);
            let clip_t = scene_t - clip.start + clip.offset;
            if clip_t < 0.0 {
                continue;
            }
            let pos = clip_t * rate_ratio * f64::from(sample_rate);
            let idx0 = pos.floor() as usize;
            if idx0 >= src_frames {
                continue;
            }
            let idx1 = (idx0 + 1).min(src_frames - 1);
            let frac = (pos - idx0 as f64) as f32;
            let l = src.stereo[idx0 * 2] * (1.0 - frac) + src.stereo[idx1 * 2] * frac;
            let r = src.stereo[idx0 * 2 + 1] * (1.0 - frac) + src.stereo[idx1 * 2 + 1] * frac;
            stereo[i * 2] += l * clip.gain;
            stereo[i * 2 + 1] += r * clip.gain;
        }
    }

    let mut mono = Vec::with_capacity(out_frames);
    for i in 0..out_frames {
        let mut l = stereo[i * 2];
        let mut r = stereo[i * 2 + 1];
        if l.abs() > 0.98 {
            l = l.signum() * (0.98 + 0.02 * (l.abs() - 0.98).tanh());
        }
        if r.abs() > 0.98 {
            r = r.signum() * (0.98 + 0.02 * (r.abs() - 0.98).tanh());
        }
        stereo[i * 2] = l;
        stereo[i * 2 + 1] = r;
        mono.push(0.5 * (l + r));
    }

    Ok(DecodedAudio {
        sample_rate,
        channels: 2,
        mono,
        stereo,
    })
}

#[derive(Clone, Copy)]
struct Complex {
    re: f32,
    im: f32,
}

fn fft_in_place(buf: &mut [Complex]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let ang = -TAU / len as f32;
        let wlen = Complex {
            re: ang.cos(),
            im: ang.sin(),
        };
        for start in (0..n).step_by(len) {
            let mut w = Complex { re: 1.0, im: 0.0 };
            for offset in 0..(len / 2) {
                let u = buf[start + offset];
                let t = buf[start + offset + len / 2];
                let v = Complex {
                    re: w.re * t.re - w.im * t.im,
                    im: w.re * t.im + w.im * t.re,
                };
                buf[start + offset] = Complex {
                    re: u.re + v.re,
                    im: u.im + v.im,
                };
                buf[start + offset + len / 2] = Complex {
                    re: u.re - v.re,
                    im: u.im - v.im,
                };
                w = Complex {
                    re: w.re * wlen.re - w.im * wlen.im,
                    im: w.re * wlen.im + w.im * wlen.re,
                };
            }
        }
        len <<= 1;
    }
}

fn windowed_fft_magnitudes(mono: &[f32], center_sample: usize) -> [f32; FFT_SIZE / 2] {
    let half = FFT_SIZE / 2;
    let start = center_sample as isize - half as isize;
    let mut buf = [Complex { re: 0.0, im: 0.0 }; FFT_SIZE];
    for (i, slot) in buf.iter_mut().enumerate() {
        let idx = start + i as isize;
        let sample = if idx >= 0 && (idx as usize) < mono.len() {
            mono[idx as usize]
        } else {
            0.0
        };
        let win = 0.5 * (1.0 - (TAU * i as f32 / (FFT_SIZE - 1) as f32).cos());
        slot.re = sample * win;
    }
    fft_in_place(&mut buf);

    let scale = 1.0 / (FFT_SIZE as f32 * 0.25);
    let mut mags = [0.0_f32; FFT_SIZE / 2];
    for (k, mag) in mags.iter_mut().enumerate() {
        let c = buf[k];
        *mag = (c.re * c.re + c.im * c.im).sqrt() * scale;
    }
    mags
}

/// Builds a 256×2 RGBA normalized texture row pair:
/// - Row 0: log-spaced frequency spectrum `[mag_log, peak_norm, raw_linear, 1.0]`
/// - Row 1: waveform window `[raw, 0.5 + 0.5 * raw, abs, 1.0]`
pub fn fft_spectrum_and_wave_256x2(
    mono: &[f32],
    center_sample: usize,
    sample_rate: u32,
) -> Vec<[f32; 4]> {
    let mags = windowed_fft_magnitudes(mono, center_sample);
    let mut out = vec![[0.0_f32; 4]; (FFT_TEX_WIDTH * FFT_TEX_HEIGHT) as usize];
    let sr = sample_rate.max(8_000) as f32;
    let f_min = 28.0_f32;
    let f_max = (sr * 0.46).min(16_000.0);
    let ratio = f_max / f_min;

    for (x, pixel) in out.iter_mut().enumerate().take(FFT_TEX_WIDTH as usize) {
        let u = x as f32 / (FFT_TEX_WIDTH - 1) as f32;
        let freq = f_min * ratio.powf(u);
        let bin_f = (freq * FFT_SIZE as f32 / sr).clamp(0.0, (mags.len() - 2) as f32);
        let b0 = bin_f.floor() as usize;
        let frac = bin_f - b0 as f32;
        let raw = mags[b0] * (1.0 - frac) + mags[b0 + 1] * frac;
        let mag_log = ((1.0 + raw * 26.0).ln() / 3.3).clamp(0.0, 1.0);
        *pixel = [mag_log, mag_log, raw, 1.0];
    }

    let half_span = (FFT_SIZE / 2) as isize;
    for (x, pixel) in out[FFT_TEX_WIDTH as usize..].iter_mut().enumerate() {
        let s_idx = center_sample as isize - half_span + (x * 4) as isize;
        let s = if s_idx >= 0 && (s_idx as usize) < mono.len() {
            mono[s_idx as usize]
        } else {
            0.0
        };
        *pixel = [
            s.clamp(-1.0, 1.0),
            (0.5 + 0.5 * s).clamp(0.0, 1.0),
            s.abs().clamp(0.0, 1.0),
            1.0,
        ];
    }

    out
}

fn envelope_smooth(raw: &[f32], fps: f64, attack: f32, release: f32) -> Vec<f32> {
    let dt = (1.0 / fps.max(1.0)) as f32;
    let a_atk = if attack <= 1e-4 {
        1.0
    } else {
        1.0 - (-dt / attack).exp()
    };
    let a_rel = if release <= 1e-4 {
        1.0
    } else {
        1.0 - (-dt / release).exp()
    };
    let mut out = Vec::with_capacity(raw.len());
    let mut env = 0.0_f32;
    for &x in raw {
        let coeff = if x > env { a_atk } else { a_rel };
        env += (x - env) * coeff;
        out.push(env);
    }
    out
}

fn normalize_peak(values: &mut [f32]) {
    let peak = values.iter().copied().fold(0.0_f32, f32::max);
    if peak > 1e-4 {
        let inv = 1.0 / peak;
        for v in values {
            *v = (*v * inv).clamp(0.0, 1.0);
        }
    }
}

/// Extracts an envelope-smoothed spectral energy band (`[lo_hz, hi_hz]`) as a `SampledTrack`.
#[allow(clippy::too_many_arguments)]
pub fn extract_band_track(
    id: &str,
    audio: &DecodedAudio,
    lo_hz: f32,
    hi_hz: f32,
    fps: f64,
    duration: f64,
    attack: f32,
    release: f32,
) -> Track {
    let steps = ((duration.max(0.01) * fps).ceil() as usize + 1).max(2);
    let sr = audio.sample_rate.max(1) as f32;
    let k0 = ((lo_hz * FFT_SIZE as f32 / sr).floor() as usize).clamp(1, FFT_SIZE / 2 - 1);
    let k1 = ((hi_hz * FFT_SIZE as f32 / sr).ceil() as usize).clamp(k0 + 1, FFT_SIZE / 2);

    let mut raw = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = (i as f64) / fps;
        let sample_idx = (t * f64::from(audio.sample_rate)).round() as usize;
        let mags = windowed_fft_magnitudes(&audio.mono, sample_idx);
        let energy: f32 = mags[k0..k1].iter().map(|m| m * m).sum();
        raw.push((energy / (k1 - k0) as f32).sqrt());
    }
    let mut smoothed = envelope_smooth(&raw, fps, attack, release);
    normalize_peak(&mut smoothed);

    Track {
        id: TrackId(id.to_string()),
        kind: TrackKind::Sampled(SampledTrack {
            start: 0.0,
            fps,
            values: smoothed,
        }),
    }
}

/// Extracts broad RMS loudness envelope normalized to `[0.0, 1.0]` as a `SampledTrack`.
pub fn extract_rms_track(
    id: &str,
    audio: &DecodedAudio,
    fps: f64,
    duration: f64,
    attack: f32,
    release: f32,
) -> Track {
    let steps = ((duration.max(0.01) * fps).ceil() as usize + 1).max(2);
    let half = (FFT_SIZE / 2) as isize;
    let mut raw = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = (i as f64) / fps;
        let center = (t * f64::from(audio.sample_rate)).round() as isize;
        let mut sq = 0.0_f32;
        let mut cnt = 0usize;
        for off in -half..half {
            let idx = center + off;
            if idx >= 0 && (idx as usize) < audio.mono.len() {
                let v = audio.mono[idx as usize];
                sq += v * v;
                cnt += 1;
            }
        }
        raw.push(if cnt > 0 {
            (sq / cnt as f32).sqrt()
        } else {
            0.0
        });
    }
    let mut smoothed = envelope_smooth(&raw, fps, attack, release);
    normalize_peak(&mut smoothed);

    Track {
        id: TrackId(id.to_string()),
        kind: TrackKind::Sampled(SampledTrack {
            start: 0.0,
            fps,
            values: smoothed,
        }),
    }
}

/// Extracts percussive transient / spectral-flux onset pulses normalized to `[0.0, 1.0]`.
pub fn extract_onset_track(id: &str, audio: &DecodedAudio, fps: f64, duration: f64) -> Track {
    let steps = ((duration.max(0.01) * fps).ceil() as usize + 1).max(2);
    let mut prev = [0.0_f32; FFT_SIZE / 2];
    let mut flux = Vec::with_capacity(steps);

    for i in 0..steps {
        let t = (i as f64) / fps;
        let center = (t * f64::from(audio.sample_rate)).round() as usize;
        let mags = windowed_fft_magnitudes(&audio.mono, center);
        let mut f = 0.0_f32;
        for k in 1..(FFT_SIZE / 2) {
            let diff = mags[k] - prev[k];
            if diff > 0.0 {
                f += diff;
            }
        }
        prev = mags;
        flux.push(f);
    }

    // Local baseline suppression keeps true percussive attacks crisp.
    let mut spikes = vec![0.0_f32; flux.len()];
    for i in 0..flux.len() {
        let lo = i.saturating_sub(6);
        let hi = (i + 7).min(flux.len());
        let mean = flux[lo..hi].iter().copied().sum::<f32>() / (hi - lo) as f32;
        spikes[i] = (flux[i] - mean * 1.25).max(0.0);
    }
    let mut env = envelope_smooth(&spikes, fps, 0.004, 0.16);
    normalize_peak(&mut env);

    Track {
        id: TrackId(id.to_string()),
        kind: TrackKind::Sampled(SampledTrack {
            start: 0.0,
            fps,
            values: env,
        }),
    }
}

/// Downsamples mono PCM into normalized absolute peak bins for the Studio Dopesheet lane.
pub fn waveform_peaks(audio: &DecodedAudio, bins: usize) -> Vec<f32> {
    let bins = bins.max(1);
    if audio.mono.is_empty() {
        return vec![0.0; bins];
    }
    let mut peaks = Vec::with_capacity(bins);
    let len = audio.mono.len();
    for b in 0..bins {
        let i0 = (b * len) / bins;
        let i1 = (((b + 1) * len) / bins).max(i0 + 1).min(len);
        let p = audio.mono[i0..i1]
            .iter()
            .fold(0.0_f32, |acc, &x| acc.max(x.abs()));
        peaks.push(p.clamp(0.0, 1.0));
    }
    peaks
}

/// Rolling real-time FFT analyzer feeding `StatefulContext::live_tracks` and `audio_fft` texture.
pub struct LiveAudioAnalyzer {
    ring: Vec<f32>,
    write_pos: usize,
    prev_mags: [f32; FFT_SIZE / 2],
    bass: f32,
    mids: f32,
    highs: f32,
    rms: f32,
    onset: f32,
    flux_avg: f32,
    latest_tex: Vec<[f32; 4]>,
    sample_rate: u32,
}

impl Default for LiveAudioAnalyzer {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl LiveAudioAnalyzer {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            ring: vec![0.0; FFT_SIZE * 2],
            write_pos: 0,
            prev_mags: [0.0; FFT_SIZE / 2],
            bass: 0.0,
            mids: 0.0,
            highs: 0.0,
            rms: 0.0,
            onset: 0.0,
            flux_avg: 0.05,
            latest_tex: vec![[0.0, 0.0, 0.0, 1.0]; (FFT_TEX_WIDTH * FFT_TEX_HEIGHT) as usize],
            sample_rate: sample_rate.max(8_000),
        }
    }

    pub fn push_samples(&mut self, interleaved: &[f32], channels: u16, sample_rate: u32) {
        self.sample_rate = sample_rate.max(8_000);
        let ch = usize::from(channels.max(1));
        if interleaved.is_empty() {
            return;
        }
        let ring_len = self.ring.len();
        for frame in interleaved.chunks(ch) {
            let m: f32 = frame.iter().copied().sum::<f32>() / frame.len() as f32;
            self.ring[self.write_pos] = m;
            self.write_pos = (self.write_pos + 1) % ring_len;
        }

        // Unroll newest `FFT_SIZE` samples sequentially for FFT & waveform extraction.
        let mut linear = [0.0_f32; FFT_SIZE];
        for (i, slot) in linear.iter_mut().enumerate() {
            let idx = (self.write_pos + ring_len - FFT_SIZE + i) % ring_len;
            *slot = self.ring[idx];
        }

        let mags = windowed_fft_magnitudes(&linear, FFT_SIZE / 2);
        let sr = self.sample_rate as f32;
        let band = |lo_hz: f32, hi_hz: f32| -> f32 {
            let k0 = ((lo_hz * FFT_SIZE as f32 / sr).floor() as usize).clamp(1, FFT_SIZE / 2 - 1);
            let k1 = ((hi_hz * FFT_SIZE as f32 / sr).ceil() as usize).clamp(k0 + 1, FFT_SIZE / 2);
            let e: f32 = mags[k0..k1].iter().map(|m| m * m).sum();
            ((e / (k1 - k0) as f32).sqrt() * 3.8).clamp(0.0, 1.0)
        };

        let raw_bass = band(25.0, 170.0);
        let raw_mids = band(250.0, 2200.0);
        let raw_highs = band(4000.0, 14000.0);
        let raw_rms = ((linear.iter().map(|x| x * x).sum::<f32>() / FFT_SIZE as f32).sqrt() * 3.2)
            .clamp(0.0, 1.0);

        let mut flux = 0.0_f32;
        for (k, &m) in mags.iter().enumerate().skip(1) {
            flux += (m - self.prev_mags[k]).max(0.0);
        }
        self.prev_mags = mags;
        self.flux_avg = self.flux_avg * 0.9 + flux * 0.1;
        let raw_onset = ((flux - self.flux_avg * 1.35).max(0.0) * 0.65).clamp(0.0, 1.0);

        let smooth = |cur: f32, target: f32| -> f32 {
            let a = if target > cur { 0.45 } else { 0.14 };
            cur + (target - cur) * a
        };
        self.bass = smooth(self.bass, raw_bass);
        self.mids = smooth(self.mids, raw_mids);
        self.highs = smooth(self.highs, raw_highs);
        self.rms = smooth(self.rms, raw_rms);
        self.onset = if raw_onset > self.onset {
            raw_onset
        } else {
            self.onset * 0.84
        };

        self.latest_tex = fft_spectrum_and_wave_256x2(&linear, FFT_SIZE / 2, self.sample_rate);
    }

    pub fn live_track_values(&self) -> HashMap<TrackId, f32> {
        HashMap::from([
            (TrackId::from("bass"), self.bass),
            (TrackId::from("mids"), self.mids),
            (TrackId::from("highs"), self.highs),
            (TrackId::from("rms"), self.rms),
            (TrackId::from("onset"), self.onset),
        ])
    }

    pub fn texture_256x2(&self) -> &[[f32; 4]] {
        &self.latest_tex
    }
}

/// Converts IEEE-754 `f32` to bit-packed `f16` for direct `Rgba16Float` GPU texture upload.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;

    if exp == 255 {
        return sign | if frac != 0 { 0x7e00 } else { 0x7c00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x800000) >> (14 - new_exp);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_fft_separates_bass_and_highs() {
        let sr = 24_000u32;
        let dur = 1.0_f64;
        let frames = (sr as f64 * dur) as usize;
        let mut stereo = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            // First half 90 Hz bass tone, second half 6 kHz high tone
            let sig = if t < 0.5 {
                0.7 * (TAU * 90.0 * t).sin()
            } else {
                0.7 * (TAU * 6000.0 * t).sin()
            };
            stereo.push(sig);
            stereo.push(sig);
        }

        let tmp = std::env::temp_dir().join("sheaf_test_audio_dsp.wav");
        write_wav_f32_stereo(&tmp, sr, &stereo).unwrap();
        let decoded = decode_audio_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(decoded.sample_rate, sr);
        assert_eq!(decoded.mono.len(), frames);

        let bass = extract_band_track("bass", &decoded, 30.0, 200.0, 60.0, dur, 0.01, 0.04);
        let highs = extract_band_track("highs", &decoded, 4000.0, 9000.0, 60.0, dur, 0.01, 0.04);
        assert!(bass.eval(0.25) > 0.7 && bass.eval(0.85) < 0.2);
        assert!(highs.eval(0.25) < 0.2 && highs.eval(0.85) > 0.7);
    }

    #[test]
    fn live_analyzer_tracks_bass_energy_and_builds_256x2_texture() {
        let mut analyzer = LiveAudioAnalyzer::new(48_000);
        let mut chunk = Vec::with_capacity(2048 * 2);
        for i in 0..2048 {
            let s = 0.8 * (TAU * 80.0 * i as f32 / 48_000.0).sin();
            chunk.push(s);
            chunk.push(s);
        }
        analyzer.push_samples(&chunk, 2, 48_000);
        let vals = analyzer.live_track_values();
        assert!(vals[&TrackId::from("bass")] > 0.25);
        assert!(vals[&TrackId::from("highs")] < 0.05);
        assert_eq!(analyzer.texture_256x2().len(), 512);
    }
}
