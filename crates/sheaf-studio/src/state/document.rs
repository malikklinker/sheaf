//! Studio persistence, reload conflict handling and asset refresh.
use super::StudioState;
use anyhow::{Context, Result};
use sheaf_engine::assets::{FileStamps, collect_stamps, watched_files};
use sheaf_engine::{
    ReflectedShader,
    loader::{SourceValues, load_document, save_edits},
    reflect_wgsl, track_store_path, validate_shader_wires,
};
use sheaf_graph::{CompiledGraph, Graph, NodeId, NodeKind, dsl, validate};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

impl StudioState {
    pub fn check_hot_reload(&mut self) -> bool {
        if self.last_poll.elapsed() < Duration::from_millis(250) {
            return false;
        }
        self.last_poll = Instant::now();
        let watched = watched_files(&self.scene_path, &self.base_dir, &self.graph);
        let current = collect_stamps(&watched);
        if current == self.file_stamps {
            return false;
        }
        if self.document_changed(&current) {
            // Observe failed/conflicting versions once. Never accept their stamps as saved.
            self.file_stamps = current;
            return self.reload_from_disk();
        }
        // Asset edits must never replace the document or clear its undo history.
        let audio_changed = self.graph.audio.iter().any(|clip| {
            let path = self.base_dir.join(&clip.path);
            current.get(&path) != self.file_stamps.get(&path)
        });
        self.file_stamps = current;
        let result = reflect_graph(&self.graph, &self.base_dir).and_then(|reflected| {
            self.reflected = reflected;
            if audio_changed {
                self.audio.load_from_graph(&self.graph, &self.base_dir)?;
            }
            Ok(())
        });
        self.document_error = result.err().map(|err| format!("{err:#}"));
        self.asset_revision = self.asset_revision.wrapping_add(1);
        self.scene_revision = self.scene_revision.wrapping_add(1);
        true
    }

    fn document_changed(&self, current: &FileStamps) -> bool {
        [&self.scene_path, &track_store_path(&self.scene_path)]
            .iter()
            .any(|path| self.document_stamps.get(*path) != current.get(*path))
    }

    pub fn reload_from_disk(&mut self) -> bool {
        if self.dirty {
            self.document_error =
                Some("Unsaved edits kept. Shift+S saves a copy. Shift+R discards edits.".into());
            return true;
        }
        self.discard_and_reload()
    }

    pub fn discard_and_reload(&mut self) -> bool {
        match load_and_reflect(&self.scene_path, &self.base_dir, self.inspect_node.as_ref()) {
            Ok((graph, source, compiled, reflected)) => {
                self.document_stamps =
                    collect_stamps(&[self.scene_path.clone(), track_store_path(&self.scene_path)]);
                self.source = source;
                self.document_error = None;
                self.asset_revision = self.asset_revision.wrapping_add(1);
                self.inspect_node = self
                    .inspect_node
                    .take()
                    .filter(|id| graph.node(id).is_some());
                self.total_frames = graph
                    .scene
                    .fps
                    .frame_count(graph.scene.duration)
                    .map_or(1, |n| n.max(1));
                self.frame = self.frame.min(self.total_frames.saturating_sub(1));
                if graph.node(&self.selected_node).is_none() {
                    self.selected_node = graph.output.clone();
                }
                self.signal_focus = None;
                self.signal_socket = None;
                self.live.reset();
                self.graph = graph;
                self.compiled = compiled;
                self.reflected = reflected;
                self.ensure_graph_layout();
                self.clamp_selected_track_and_key();
                let audio_err = self
                    .audio
                    .load_from_graph(&self.graph, &self.base_dir)
                    .err();
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.file_stamps = collect_stamps(&watched_files(
                    &self.scene_path,
                    &self.base_dir,
                    &self.graph,
                ));
                self.last_error = audio_err.map(|e| format!("{e:#}"));
                self.dirty = false;
                self.scene_revision = self.scene_revision.wrapping_add(1);
                true
            }
            Err(err) => {
                self.document_error = Some(format!("{err:#}"));
                true
            }
        }
    }

    /// Save an independent, reloadable snapshot beside the source so relative assets resolve.
    pub fn save_copy(&mut self) {
        let result = (|| -> Result<PathBuf> {
            let mut name = self.scene_path.as_os_str().to_owned();
            name.push(".local.json");
            let path = PathBuf::from(name);
            let json = serde_json::to_vec_pretty(&self.graph)?;
            let mut file = std::fs::File::create_new(&path).with_context(|| {
                format!(
                    "cannot create {} (move any existing copy first)",
                    path.display()
                )
            })?;
            std::io::Write::write_all(&mut file, &json)?;
            file.sync_all()?;
            Ok(path)
        })();
        self.document_error = Some(match result {
            Ok(path) => format!(
                "Local copy saved to {}. Shift+R reloads the original.",
                path.display()
            ),
            Err(err) => format!("Save copy failed: {err:#}"),
        });
    }

    pub fn save_scene(&mut self) {
        let is_dsl = self
            .scene_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("sheaf"));

        let current =
            collect_stamps(&[self.scene_path.clone(), track_store_path(&self.scene_path)]);
        if self.document_changed(&current) {
            self.document_error = Some(
                "Save blocked: source or sidecar changed on disk. Shift+S saves a copy. Shift+R discards local edits."
                    .into(),
            );
            return;
        }
        let result = (|| -> Result<()> {
            save_edits(&self.scene_path, &self.graph, &self.source)?;
            // If the second write fails, our own new sidecar must not block a retry.
            self.record_write(track_store_path(&self.scene_path));
            if is_dsl {
                let formatted = dsl::format_graph(&self.graph);
                sheaf_engine::loader::replace_file(&self.scene_path, formatted.as_bytes())
                    .with_context(|| format!("write {}", self.scene_path.display()))?;
                self.record_write(self.scene_path.clone());
            }
            Ok(())
        })();

        match result {
            Ok(()) => {
                self.dirty = false;
                self.document_error = None;
                self.last_error = None;
                self.save_layout();
            }
            Err(err) => {
                self.document_error = Some(format!("save failed: {err:#}"));
            }
        }
    }

    fn record_write(&mut self, path: PathBuf) {
        let written = collect_stamps(&[path]);
        self.document_stamps.extend(written.clone());
        self.file_stamps.extend(written);
    }
}

pub(super) fn load_and_reflect(
    scene_path: &Path,
    base_dir: &Path,
    inspect_node: Option<&NodeId>,
) -> Result<(
    Graph,
    SourceValues,
    CompiledGraph,
    HashMap<NodeId, ReflectedShader>,
)> {
    let (graph, source) = load_document(scene_path)?;
    let target = inspect_node.filter(|id| graph.node(id).is_some());
    let compiled = validate::compile(&graph, target)?;

    let reflected = reflect_graph(&graph, base_dir)?;
    Ok((graph, source, compiled, reflected))
}

fn reflect_graph(graph: &Graph, base_dir: &Path) -> Result<HashMap<NodeId, ReflectedShader>> {
    let mut reflected = HashMap::new();
    for node in &graph.nodes {
        if let NodeKind::Shader {
            path,
            entry,
            inputs,
            ..
        } = &node.kind
        {
            let wgsl = sheaf_engine::presets::shader_source(base_dir, path)?;
            let refl = reflect_wgsl(&wgsl, entry.as_deref())
                .with_context(|| format!("reflect `{}` ({})", node.id, path))?;
            validate_shader_wires(node.id.as_str(), inputs, &refl)?;
            reflected.insert(node.id.clone(), refl);
        }
    }

    Ok(reflected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    #[test]
    fn asset_changes_keep_undo_and_external_document_conflicts_block_save() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "sheaf-studio-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let path = dir.join("scene.sheaf");
        let shader = dir.join("field.wgsl");
        let src = r#"scene 64x64 @ 24fps, duration 1s
field = shader("field.wgsl")
title = text("hello", size: 12.0, pos: [0.0, 0.0], color: [1.0, 1.0, 1.0, 1.0], opacity: 1.0)
out = composite(field, title: over)
"#;
        let wgsl = "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
        std::fs::write(&path, src)?;
        std::fs::write(&shader, wgsl)?;
        let mut state = StudioState::load(path.clone(), None, None, None, None, None)?;
        let initial = state.graph.clone();
        state.cycle_composite_blend(&NodeId::from("out"), 0);
        let edited = state.graph.clone();
        assert_ne!(initial, edited);
        let plan = state.plan_revision;
        state.set_frame(1);
        assert_eq!(plan, state.plan_revision);
        std::fs::write(&shader, format!("{wgsl}\n// changed"))?;
        state.last_poll -= Duration::from_secs(1);
        assert!(state.check_hot_reload());
        assert!(state.document_error.is_none());
        assert!(state.dirty);
        assert_eq!(state.graph, edited);
        assert!(state.undo());
        assert_eq!(state.graph, initial);
        assert!(state.redo());
        let external = src.replace("hello", "externally changed");
        std::fs::write(&path, &external)?;
        state.last_poll -= Duration::from_secs(1);
        assert!(state.check_hot_reload());
        state.save_scene();
        assert!(state.document_error.is_some());
        assert!(state.dirty);
        assert_eq!(state.graph, edited);
        assert_eq!(std::fs::read_to_string(&path)?, external);
        state.save_copy();
        let copy = dir.join("scene.sheaf.local.json");
        assert_eq!(sheaf_engine::load_graph(&copy)?, edited);
        assert!(state.dirty);
        state.discard_and_reload();
        assert!(!state.dirty);
        assert_ne!(state.graph, edited);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
    #[test]
    fn signal_edits_are_transactional_and_survive_replay() -> Result<()> {
        use sheaf_graph::{TrackId, signal::Op};
        let dir = std::env::temp_dir().join(format!(
            "sheaf-signals-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let path = dir.join("scene.json");
        let mut doc = serde_json::json!({
            "scene":{"width":64,"height":64,"fps":{"numerator":24,"denominator":1},"duration":1.0},
            "signals":{"hz":120,"ops":[{"Input":["knob",[0.5]]},{"Const":2.0},{"Mul":[0,1]}],"outputs":{"knob":0,"gain":2}},
            "nodes":[{"id":"field","kind":{"Shader":{"path":"field.wgsl","entry":null,"params":{},"inputs":{}}}}],
            "output":"field"
        });
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        std::fs::write(
            dir.join("field.wgsl"),
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        )?;
        let mut s = StudioState::load(path.clone(), None, None, None, Some("signals"), None)?;
        let gain = TrackId::from("gain");
        assert_eq!(s.graph.tracks[&gain].eval(0.0), 1.0);
        s.edit_signal(2, Op::Mul(0, 2));
        assert!(!s.dirty);
        assert!(!s.undo());
        s.edit_signal(1, Op::Const(4.0));
        assert_eq!(s.graph.tracks[&gain].eval(0.0), 2.0);
        assert!(s.undo());
        assert_eq!(s.graph.tracks[&gain].eval(0.0), 1.0);
        assert!(s.redo());
        s.save_scene();
        assert!(!s.dirty, "{:?}", s.document_error);
        doc["signals"]["ops"][0]["Input"][1] = serde_json::json!([0.75, 0.0]);
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        let replay = sheaf_engine::load_graph(&path)?;
        assert_eq!(replay.tracks[&gain].eval(0.0), 3.0);
        assert_eq!(replay.tracks[&gain].eval(1.0), 0.0);
        doc["signals"]["ops"][1]["Const"] = 3.0.into();
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        assert!(
            sheaf_engine::load_graph(&path)
                .unwrap_err()
                .to_string()
                .contains("signal override conflict")
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
