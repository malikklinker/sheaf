//! Synchronized studio timeline audio playback (`rune::AudioOutput`) and live
//! VJ microphone/loopback FFT capture (`rune::AudioInputStream`).

use anyhow::{Context, Result};
use rune::{
    AudioInputConfig, AudioInputDevice, AudioInputStream, AudioOutput, AudioOutputSpec,
    SampleFormat, list_audio_input_devices,
};
use sheaf_engine::{DecodedAudio, LiveAudioAnalyzer, mix_audio_clips, waveform_peaks};
use sheaf_graph::{Graph, TrackId};
use std::collections::HashMap;
use std::path::Path;

const AUDIO_RATE: u32 = 48_000;
const AUDIO_CHANNELS: u16 = 2;

/// Studio runtime audio state: pre-mixed timeline PCM playback + optional live mic analyzer.
pub struct StudioAudio {
    pub waveform_peaks: Vec<f32>,
    pub clip_count: usize,
    mixed: Option<DecodedAudio>,
    output: Option<AudioOutput>,
    was_playing: bool,
    cursor_frame: usize,
    live_input: Option<AudioInputStream>,
    input_devices: Vec<AudioInputDevice>,
    selected_device_idx: usize,
    analyzer: LiveAudioAnalyzer,
    live_scratch: Vec<f32>,
}

impl Default for StudioAudio {
    fn default() -> Self {
        Self {
            waveform_peaks: Vec::new(),
            clip_count: 0,
            mixed: None,
            output: None,
            was_playing: false,
            cursor_frame: 0,
            live_input: None,
            input_devices: Vec::new(),
            selected_device_idx: 0,
            analyzer: LiveAudioAnalyzer::new(AUDIO_RATE),
            live_scratch: vec![0.0_f32; 4096],
        }
    }
}

impl StudioAudio {
    /// Decodes and mixes `graph.audio` clips (48 kHz stereo) + extracts Dopesheet peaks.
    pub fn load_from_graph(&mut self, graph: &Graph, base_dir: &Path) -> Result<()> {
        self.clip_count = graph.audio.len();
        self.cursor_frame = 0;
        self.was_playing = false;
        if let Some(out) = &self.output {
            out.pause();
            out.flush();
        }
        if graph.audio.is_empty() {
            self.mixed = None;
            self.waveform_peaks.clear();
            return Ok(());
        }

        let decoded = mix_audio_clips(
            &graph.audio,
            base_dir,
            0.0,
            graph.scene.duration,
            AUDIO_RATE,
        )?;
        self.waveform_peaks = waveform_peaks(&decoded, 256);
        self.mixed = Some(decoded);
        Ok(())
    }

    /// Synchronizes playback state and feeds interleaved `f32` chunks on timeline play.
    pub fn sync_playback(&mut self, playing: bool, time_sec: f64) {
        let Some(mixed) = &self.mixed else {
            if self.was_playing
                && let Some(out) = &self.output
            {
                out.pause();
            }
            self.was_playing = false;
            return;
        };

        if !playing {
            if self.was_playing
                && let Some(out) = &self.output
            {
                out.pause();
            }
            self.was_playing = false;
            return;
        }

        if self.output.is_none() {
            let spec = AudioOutputSpec::new(SampleFormat::F32, AUDIO_RATE, AUDIO_CHANNELS)
                .app_name("Sheaf Studio")
                .stream_name("Timeline");
            match AudioOutput::open(spec) {
                Ok(out) => self.output = Some(out),
                Err(_) => return,
            }
        }
        let Some(out) = &self.output else {
            return;
        };

        let total_frames = mixed.stereo.len() / usize::from(AUDIO_CHANNELS);
        let target_frame =
            ((time_sec.max(0.0) * f64::from(AUDIO_RATE)).round() as usize).min(total_frames);

        if !self.was_playing || target_frame.abs_diff(self.cursor_frame) > (AUDIO_RATE as usize / 5)
        {
            out.flush();
            self.cursor_frame = target_frame;
        }

        let free = out.free_frames().min(4800);
        if free > 0 && self.cursor_frame < total_frames {
            let end_frame = (self.cursor_frame + free).min(total_frames);
            let slice = &mixed.stereo[self.cursor_frame * 2..end_frame * 2];
            if let Ok(accepted) = out.push_f32(slice) {
                self.cursor_frame += accepted;
            }
        }
        if !self.was_playing {
            out.play();
        }
        self.was_playing = true;
    }

    pub fn is_live_input_active(&self) -> bool {
        self.live_input.is_some()
    }

    pub fn refresh_input_devices(&mut self) {
        let prev_id = self
            .input_devices
            .get(self.selected_device_idx)
            .map(|d| d.id.clone());
        self.input_devices = list_audio_input_devices();
        if self.input_devices.is_empty() {
            self.selected_device_idx = 0;
            return;
        }
        if let Some(id) = prev_id
            && let Some(pos) = self.input_devices.iter().position(|d| d.id == id)
        {
            self.selected_device_idx = pos;
            return;
        }
        self.selected_device_idx = self
            .input_devices
            .iter()
            .position(|d| d.is_default)
            .unwrap_or(0);
    }

    pub fn selected_device_label(&self) -> String {
        let Some(dev) = self.input_devices.get(self.selected_device_idx) else {
            return "Default".to_string();
        };
        let name = dev.name();
        if name.chars().count() <= 14 {
            name.to_string()
        } else {
            let mut out: String = name.chars().take(13).collect();
            out.push('…');
            out
        }
    }

    pub fn toggle_live_input(&mut self) -> Result<bool> {
        if self.live_input.is_some() {
            self.stop_live_input();
            return Ok(false);
        }
        if self.input_devices.is_empty() {
            self.refresh_input_devices();
        }
        self.open_selected_input_stream()?;
        Ok(true)
    }

    pub fn cycle_input_device(&mut self) -> Result<String> {
        self.refresh_input_devices();
        if self.input_devices.is_empty() {
            return Ok("Default".to_string());
        }
        self.selected_device_idx = (self.selected_device_idx + 1) % self.input_devices.len();
        let name = self.input_devices[self.selected_device_idx].name.clone();
        if self.live_input.is_some() {
            self.stop_live_input();
            self.open_selected_input_stream()?;
        }
        Ok(name)
    }

    fn open_selected_input_stream(&mut self) -> Result<()> {
        let mut cfg = AudioInputConfig::default();
        if let Some(dev) = self.input_devices.get(self.selected_device_idx) {
            cfg = cfg.device_id(dev.id());
        }
        let stream =
            AudioInputStream::open(cfg).context("open OS microphone/audio input stream")?;
        self.analyzer = LiveAudioAnalyzer::new(stream.sample_rate());
        self.live_input = Some(stream);
        Ok(())
    }

    pub fn stop_live_input(&mut self) {
        if let Some(stream) = self.live_input.take() {
            stream.stop();
        }
    }

    /// Reads newly captured live samples into `LiveAudioAnalyzer`; returns `true` when updated.
    pub fn poll_live_input(&mut self) -> bool {
        let Some(stream) = &self.live_input else {
            return false;
        };
        let mut updated = false;
        loop {
            let n = stream.try_read_samples(&mut self.live_scratch);
            if n == 0 {
                break;
            }
            self.analyzer.push_samples(
                &self.live_scratch[..n],
                stream.channels(),
                stream.sample_rate(),
            );
            updated = true;
        }
        updated
    }

    pub fn live_tracks(&self) -> HashMap<TrackId, f32> {
        self.analyzer.live_track_values()
    }

    pub fn live_fft_256x2(&self) -> &[[f32; 4]] {
        self.analyzer.texture_256x2()
    }
}
