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

/// A bounded in-memory snapshot of the actual interleaved device samples.
/// Never splice two devices into one file or silently compact a ring overrun.
pub(crate) struct MicrophoneTake {
    rate: u32,
    channels: u16,
    generation: u64,
    dropped: u64,
    samples: Vec<f32>,
    pub interruption: Option<&'static str>,
}

impl MicrophoneTake {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    fn append(&mut self, samples: &[f32], generation: u64, dropped: u64) {
        const MAX_SAMPLES: usize = 128 * 1024 * 1024 / size_of::<f32>();
        if self.interruption.is_some() {
            return;
        }
        if generation != self.generation {
            self.interruption = Some("Microphone device changed");
        } else if dropped != self.dropped {
            self.interruption = Some("Microphone input overflowed");
        } else if samples.len() > MAX_SAMPLES - self.samples.len() {
            self.interruption = Some("Microphone capture reached 128 MiB");
        } else if !samples.len().is_multiple_of(usize::from(self.channels))
            || !samples.iter().all(|v| v.is_finite())
        {
            self.interruption = Some("Invalid microphone samples");
        } else {
            self.samples.extend_from_slice(samples);
        }
    }

    /// IEEE float WAV with a fact chunk. Preserve the exact samples used by the analyzer.
    pub fn write_wav(&self, mut writer: impl std::io::Write) -> std::io::Result<()> {
        let data_bytes = (self.samples.len() * size_of::<f32>()) as u32;
        let frames = self.samples.len() as u32 / u32::from(self.channels);
        let block = self.channels * 4;
        writer.write_all(b"RIFF")?;
        writer.write_all(&(48 + data_bytes).to_le_bytes())?;
        writer.write_all(b"WAVEfmt ")?;
        writer.write_all(&16u32.to_le_bytes())?;
        writer.write_all(&3u16.to_le_bytes())?;
        writer.write_all(&self.channels.to_le_bytes())?;
        writer.write_all(&self.rate.to_le_bytes())?;
        writer.write_all(&(self.rate * u32::from(block)).to_le_bytes())?;
        writer.write_all(&block.to_le_bytes())?;
        writer.write_all(&32u16.to_le_bytes())?;
        writer.write_all(b"fact")?;
        writer.write_all(&4u32.to_le_bytes())?;
        writer.write_all(&frames.to_le_bytes())?;
        writer.write_all(b"data")?;
        writer.write_all(&data_bytes.to_le_bytes())?;
        #[cfg(target_endian = "little")]
        writer.write_all(bytemuck::cast_slice(&self.samples))?;
        #[cfg(target_endian = "big")]
        for sample in &self.samples {
            writer.write_all(&sample.to_le_bytes())?;
        }
        Ok(())
    }
}

/// Studio runtime audio state: pre-mixed timeline PCM playback + optional live mic analyzer.
pub struct StudioAudio {
    pub waveform_peaks: Vec<f32>,
    pub clip_count: usize,
    mixed: Option<DecodedAudio>,
    output: Option<AudioOutput>,
    was_playing: bool,
    cursor_frame: usize,
    live_input: Option<AudioInputStream>,
    input_generation: u64,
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
            input_generation: 0,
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
        self.input_generation = self.input_generation.wrapping_add(1);
        self.live_input = Some(stream);
        Ok(())
    }

    pub fn stop_live_input(&mut self) {
        if let Some(stream) = self.live_input.take() {
            stream.stop();
        }
    }

    pub(crate) fn begin_microphone_take(&self) -> Option<MicrophoneTake> {
        let stream = self.live_input.as_ref()?;
        // Unread samples from before the user pressed Record are not part of the take.
        stream.clear();
        Some(MicrophoneTake {
            channels: stream.channels(),
            rate: stream.sample_rate(),
            generation: self.input_generation,
            dropped: stream.dropped_samples(),
            samples: Vec::new(),
            interruption: None,
        })
    }

    /// Reads newly captured live samples into `LiveAudioAnalyzer`; returns `true` when updated.
    pub fn poll_live_input(&mut self, mut take: Option<&mut MicrophoneTake>) -> bool {
        let Some(stream) = &self.live_input else {
            if let Some(take) = take {
                take.interruption = Some("Microphone stopped");
            }
            return false;
        };
        let mut updated = false;
        loop {
            let n = stream.try_read_samples(&mut self.live_scratch);
            if n == 0 {
                break;
            }
            if let Some(take) = take.as_deref_mut() {
                take.append(
                    &self.live_scratch[..n],
                    self.input_generation,
                    stream.dropped_samples(),
                );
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

#[cfg(test)]
mod tests {
    use super::*;

    fn take() -> MicrophoneTake {
        MicrophoneTake {
            rate: 44100,
            channels: 2,
            generation: 7,
            dropped: 3,
            samples: Vec::new(),
            interruption: None,
        }
    }

    #[test]
    fn microphone_wav_round_trips_the_input_stream() {
        let mut take = take();
        let samples = [0.12345678, -0.05, 1.0, 0.0];
        take.append(&samples, 7, 3);
        let mut bytes = Vec::new();
        take.write_wav(&mut bytes).unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize + 8,
            bytes.len()
        );
        let decoded = sheaf_engine::audio::decode_wav_bytes(&bytes).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (44100, 2));
        assert_eq!(decoded.stereo, samples);
    }

    #[test]
    fn microphone_never_concatenates_discontinuous_samples() {
        for (generation, dropped) in [(8, 3), (7, 4)] {
            let mut take = take();
            take.append(&[0.1, 0.2], 7, 3);
            take.append(&[0.3, 0.4], generation, dropped);
            take.append(&[0.5, 0.6], 7, 3);
            assert!(take.interruption.is_some());
            assert_eq!(take.samples, [0.1, 0.2]);
        }
    }
}
