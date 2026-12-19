//! Opt-in localhost controls and fixed-tick capture of declared scalar inputs.
use crate::{audio_rt::MicrophoneTake, state::StudioState};
use sheaf_graph::{
    ExecutionMode, TrackId,
    signal::{Op, Runtime, Signals},
};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fs::File,
    io::{BufWriter, ErrorKind, Write},
    net::UdpSocket,
    path::{Path, PathBuf},
};

#[derive(serde::Serialize)]
struct Take<'a> {
    version: u32,
    hz: u32,
    inputs: &'a BTreeMap<TrackId, Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<String>,
}

// Only remove partial files we created ourselves. A failed save leaves the
// paused in-memory take intact, so the user can retry with C.
fn write_new(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let file = File::create_new(path)?;
    let mut writer = BufWriter::new(file);
    let result = write(&mut writer).and_then(|()| {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    });
    drop(writer);
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

fn save_take(
    base: &Path,
    stem: &str,
    hz: u32,
    inputs: &BTreeMap<TrackId, Vec<f32>>,
    microphone: Option<&MicrophoneTake>,
) -> anyhow::Result<PathBuf> {
    let audio = if let Some(take) = microphone.filter(|m| !m.is_empty()) {
        let name = format!("{stem}.wav");
        write_new(&base.join(&name), |writer| Ok(take.write_wav(writer)?))?;
        Some(name)
    } else {
        None
    };
    let take = Take {
        version: 1,
        hz,
        inputs,
        audio,
    };
    let path = base.join(format!("{stem}.json"));
    if let Err(err) = write_new(&path, |writer| Ok(serde_json::to_writer(writer, &take)?)) {
        if let Some(name) = take.audio {
            let _ = std::fs::remove_file(base.join(name));
        }
        return Err(err);
    }
    Ok(path)
}

fn apply_controls(p: &Signals, controls: &mut HashMap<TrackId, f32>, bytes: &[u8]) {
    if bytes.len() > 4096 {
        return;
    }
    if let Ok(packet) = serde_json::from_slice::<HashMap<TrackId, f32>>(bytes) {
        for (id, value) in packet {
            if value.is_finite()
                && p.outputs
                    .get(&id)
                    .is_some_and(|&i| matches!(p.ops.get(i),Some(Op::Input(input,_)) if input==&id))
            {
                controls.insert(id, value);
            }
        }
    }
}

#[derive(Default)]
pub struct Live {
    socket: Option<UdpSocket>,
    controls: HashMap<TrackId, f32>,
    runtime: Option<Runtime>,
    elapsed: f64,
    pub values: HashMap<TrackId, f32>,
    pub history: HashMap<TrackId, VecDeque<f32>>,
    recording: Option<BTreeMap<TrackId, Vec<f32>>>,
    capture_hz: u32,
    microphone: Option<MicrophoneTake>,
    paused: bool,
    pub status: String,
}

impl Live {
    pub fn has_take(&self) -> bool {
        self.recording.is_some()
    }
    pub(crate) fn microphone(&mut self) -> Option<&mut MicrophoneTake> {
        if self.paused {
            None
        } else {
            self.microphone.as_mut()
        }
    }

    pub fn reset(&mut self) {
        self.runtime = None;
        self.elapsed = 0.0;
        self.values.clear();
        self.history.clear();
        if !self.paused && self.recording.is_some() {
            self.paused = true;
            self.status = "Capture stopped by scene change • C to save".into();
        }
    }

    fn receive(&mut self, p: &Signals) -> anyhow::Result<()> {
        let Some(socket) = &self.socket else {
            return Ok(());
        };
        // One extra byte distinguishes a truncated UDP packet from a valid one.
        let mut buf = [0u8; 4097];
        for _ in 0..64 {
            match socket.recv(&mut buf) {
                Ok(n) => {
                    apply_controls(p, &mut self.controls, &buf[..n]);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
}

impl StudioState {
    pub fn toggle_capture(&mut self) -> anyhow::Result<()> {
        let live = &mut self.live;
        if let Some(inputs) = &live.recording {
            if !inputs.values().any(|v| !v.is_empty()) {
                live.recording = None;
                live.microphone = None;
                live.status = "Empty capture cancelled".into();
                return Ok(());
            }
            live.paused = true;
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let path = save_take(
                &self.base_dir,
                &format!("take-{stamp}"),
                live.capture_hz,
                inputs,
                live.microphone.as_ref(),
            )?;
            live.recording = None;
            live.microphone = None;
            live.status = format!("Saved {}", path.display());
        } else {
            anyhow::ensure!(
                self.graph.scene.mode == ExecutionMode::Stateful,
                "Capture requires Stateful mode"
            );
            let Some(p) = &self.graph.signals else {
                anyhow::bail!("No signal program")
            };
            live.capture_hz = p.hz;
            live.paused = false;
            let mut inputs = BTreeMap::new();
            for op in &p.ops {
                if let Op::Input(id, _) = op {
                    inputs.insert(id.clone(), Vec::new());
                }
            }
            anyhow::ensure!(!inputs.is_empty(), "Declare scene.input() before recording");
            live.reset();
            live.recording = Some(inputs);
            live.microphone = if std::env::var("SHEAF_RECORD_AUDIO").as_deref() == Ok("1") {
                self.audio.begin_microphone_take()
            } else {
                None
            };
            live.status = if live.microphone.is_some() {
                "REC + MIC WAV • C to save"
            } else {
                "REC • C to save"
            }
            .into();
        }
        Ok(())
    }

    pub fn poll_signals(&mut self, dt: f64) -> anyhow::Result<bool> {
        let result = self.advance_signals(dt);
        if result.is_err() {
            // A failed instruction can leave earlier operands mutated. Restart
            // cleanly on recovery, preserving only complete ticks of a take.
            self.live.reset();
        }
        result
    }

    fn advance_signals(&mut self, dt: f64) -> anyhow::Result<bool> {
        let live = &mut self.live;
        let Some(p) = self
            .graph
            .signals
            .as_ref()
            .filter(|_| self.graph.scene.mode == ExecutionMode::Stateful)
        else {
            live.reset();
            live.socket = None;
            live.controls.clear();
            return Ok(false);
        };
        if let Some(reason) = live.microphone().and_then(|m| m.interruption) {
            anyhow::bail!("{reason} • C to save partial take");
        }
        if live.socket.is_none()
            && let Ok(port) = std::env::var("SHEAF_CONTROL_PORT")
        {
            let socket = UdpSocket::bind(("127.0.0.1", port.parse::<u16>()?))?;
            socket.set_nonblocking(true)?;
            live.socket = Some(socket);
        }
        live.receive(p)?;
        let mic = self.audio.is_live_input_active();
        if !mic && live.socket.is_none() && (live.recording.is_none() || live.paused) {
            let changed = live.runtime.is_some();
            live.reset();
            return Ok(changed);
        }
        if live.runtime.is_none() {
            live.runtime = Some(p.runtime(&self.graph.tracks).map_err(anyhow::Error::msg)?);
            live.elapsed = 1.0;
        } else {
            live.elapsed += dt * p.hz as f64;
        }
        if live.elapsed < 1.0 {
            return Ok(false);
        }
        let audio = if mic {
            self.audio.live_tracks()
        } else {
            HashMap::new()
        };
        let mut inputs = HashMap::new();
        for op in &p.ops {
            if let Op::Input(id, _) = op
                && let Some(v) = live.controls.get(id).or_else(|| audio.get(id))
            {
                inputs.insert(id.clone(), *v);
            }
        }
        // Keep UI responsive after a stall. Carry remaining ticks into the next poll.
        for _ in 0..(live.elapsed as usize).min(512) {
            live.elapsed -= 1.0;
            let values = live
                .runtime
                .as_mut()
                .unwrap()
                .step(&self.graph.tracks, &inputs)
                .map_err(anyhow::Error::msg)?;
            // Validate the entire tick before publishing or recording any channel.
            for (id, &i) in &p.outputs {
                anyhow::ensure!((values[i] as f32).is_finite(), "Overflow in {id}");
            }
            for (id, &i) in &p.outputs {
                let value = values[i] as f32;
                live.values.insert(id.clone(), value);
                let history = live.history.entry(id.clone()).or_default();
                if history.len() == 241 {
                    history.pop_front();
                }
                history.push_back(value);
                if !live.paused
                    && let Some(samples) = live.recording.as_mut().and_then(|r| r.get_mut(id))
                {
                    samples.push(value);
                }
            }
            if !live.paused
                && live.recording.as_ref().is_some_and(|r| {
                    r.values().next().is_some_and(|v| {
                        v.len() >= (self.graph.scene.duration * p.hz as f64).ceil() as usize + 1
                    })
                })
            {
                self.toggle_capture()?;
                return Ok(true);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_accept_only_valid_declared_inputs() {
        let program: Signals = serde_json::from_str(
            r#"{
            "hz":120,
            "ops":[{"Input":["gain",[0.0]]},"Time"],
            "outputs":{"gain":0,"clock":1}
        }"#,
        )
        .unwrap();
        let mut controls = HashMap::new();
        apply_controls(
            &program,
            &mut controls,
            br#"{"unknown":1,"clock":3,"gain":0.75}"#,
        );
        apply_controls(&program, &mut controls, br#"{"gain":1e100}"#);
        apply_controls(&program, &mut controls, br#"{"gain":"invalid"}"#);
        let mut oversized = br#"{"gain":0.1}"#.to_vec();
        oversized.resize(4097, b' ');
        apply_controls(&program, &mut controls, &oversized);
        assert_eq!(controls, HashMap::from([(TrackId::from("gain"), 0.75)]));
    }

    #[test]
    fn save_is_exclusive_and_scalar_takes_omit_audio() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let stem = format!("sheaf-take-test-{stamp}");
        let dir = std::env::temp_dir();
        let inputs = BTreeMap::from([(TrackId::from("gain"), vec![0.0, 0.5, 1.0])]);
        let path = save_take(&dir, &stem, 120, &inputs, None).unwrap();
        assert!(save_take(&dir, &stem, 1, &BTreeMap::new(), None).is_err());
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            data,
            serde_json::json!({"version":1,"hz":120,"inputs":{"gain":[0.0,0.5,1.0]}})
        );
    }
    #[test]
    fn studio_capture_preserves_tick_order_across_poll_intervals() -> anyhow::Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/reactive/scene.py");
        let mut state = StudioState::load(path, None, None, None, None, None)?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sheaf-record-{stamp}"));
        std::fs::create_dir(&dir)?;
        state.base_dir = dir.clone();
        state.graph.scene.mode = ExecutionMode::Stateful;
        state.toggle_capture()?;
        state.live.controls.insert(TrackId::from("knob"), 0.25);
        state.poll_signals(0.0)?;
        state.live.controls.insert(TrackId::from("knob"), 0.75);
        state.poll_signals(1.0 / 30.0)?;
        state.toggle_capture()?;
        let take = std::fs::read_dir(&dir)?.next().unwrap()?.path();
        let data: serde_json::Value = serde_json::from_slice(&std::fs::read(&take)?)?;
        assert_eq!(
            data["inputs"]["knob"],
            serde_json::json!([0.25, 0.75, 0.75, 0.75, 0.75])
        );
        let output = std::process::Command::new("python3")
            .arg(&state.scene_path)
            .env("SHEAF_TAKE", &take)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut graph: sheaf_graph::Graph = serde_json::from_slice(&output.stdout)?;
        graph.bake_signals().map_err(anyhow::Error::msg)?;
        for (id, values) in &state.live.history {
            for (i, value) in values.iter().enumerate() {
                assert_eq!(
                    graph.tracks[id].eval(i as f64 / 120.0),
                    *value,
                    "{id} tick {i}"
                );
            }
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
