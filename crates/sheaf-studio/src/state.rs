//! Application state, hot-reload watcher, live parameter editing, and sidecar `.layout` persistence.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sheaf_engine::{PoolStats, ReflectedShader, reflect_wgsl, validate_shader_wires};
use sheaf_graph::{
    CompiledGraph, Graph, NodeId, NodeKind, ParamExpr, ParamValue, Sample, dsl, validate,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

#[derive(Serialize, Deserialize)]
struct StudioLayout {
    selected_node: Option<String>,
    inspect_node: Option<String>,
    frame: u64,
}

/// Complete authoring & playback state for `sheaf-studio`.
pub struct StudioState {
    pub scene_path: PathBuf,
    pub base_dir: PathBuf,
    pub graph: Graph,
    pub compiled: CompiledGraph,
    pub reflected: HashMap<NodeId, ReflectedShader>,

    pub playing: bool,
    pub looping: bool,
    pub frame: u64,
    pub total_frames: u64,
    pub accum_secs: f64,

    pub selected_node: NodeId,
    /// `None` renders `graph.output`; `Some(id)` routes that intermediate pass to the viewport.
    pub inspect_node: Option<NodeId>,

    pub last_pool_stats: PoolStats,
    pub last_pass_count: usize,
    pub last_error: Option<String>,
    pub dirty: bool,
    /// Incremented whenever the scene should be re-rendered on the GPU (scrub, param edit, reload).
    pub scene_revision: u64,

    last_poll: Instant,
    file_stamps: HashMap<PathBuf, (SystemTime, u64)>,
}

impl StudioState {
    pub fn load(
        scene_path: PathBuf,
        initial_frame: Option<u64>,
        initial_node: Option<NodeId>,
    ) -> Result<Self> {
        let base_dir = scene_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let (graph, compiled, reflected) = load_and_reflect(&scene_path, &base_dir, None)?;
        let total_frames = graph.scene.fps.frame_count(graph.scene.duration)?.max(1);
        let selected_node = graph.output.clone();
        let file_stamps = collect_stamps(&watched_files(&scene_path, &base_dir, &graph));

        let mut state = Self {
            scene_path,
            base_dir,
            graph,
            compiled,
            reflected,
            playing: false,
            looping: true,
            frame: 0,
            total_frames,
            accum_secs: 0.0,
            selected_node,
            inspect_node: None,
            last_pool_stats: PoolStats::default(),
            last_pass_count: 0,
            last_error: None,
            dirty: false,
            scene_revision: 1,
            last_poll: Instant::now(),
            file_stamps,
        };

        state.load_layout();
        if let Some(frame) = initial_frame {
            state.frame = frame.min(state.total_frames.saturating_sub(1));
        }
        if let Some(node) = initial_node {
            state.set_inspect_node(Some(node.clone()));
            state.selected_node = node;
        }
        Ok(state)
    }

    pub fn current_sample(&self) -> Sample {
        self.graph.scene.fps.sample(self.frame)
    }

    pub fn set_frame(&mut self, frame: u64) {
        let clamped = frame.min(self.total_frames.saturating_sub(1));
        if self.frame != clamped {
            self.frame = clamped;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn step_frame(&mut self, delta: i64) {
        let max_frame = self.total_frames.saturating_sub(1) as i64;
        let next = (self.frame as i64 + delta).clamp(0, max_frame) as u64;
        self.playing = false;
        self.set_frame(next);
    }

    pub fn advance(&mut self, dt: f64) -> bool {
        if !self.playing || self.total_frames <= 1 {
            return false;
        }
        let step_secs = 1.0 / self.graph.scene.fps.as_f64();
        self.accum_secs += dt.clamp(0.0, 0.25);
        let mut changed = false;
        while self.accum_secs >= step_secs {
            self.accum_secs -= step_secs;
            if self.frame + 1 < self.total_frames {
                self.frame += 1;
                changed = true;
            } else if self.looping {
                self.frame = 0;
                changed = true;
            } else {
                self.playing = false;
                break;
            }
        }
        if changed {
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
        changed
    }

    pub fn set_inspect_node(&mut self, target: Option<NodeId>) {
        if self.inspect_node == target {
            return;
        }
        match validate::compile(&self.graph, target.as_ref()) {
            Ok(compiled) => {
                self.inspect_node = target;
                self.compiled = compiled;
                self.last_error = None;
                self.scene_revision = self.scene_revision.wrapping_add(1);
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
            }
        }
    }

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
        self.file_stamps = current;
        self.reload_from_disk()
    }

    pub fn reload_from_disk(&mut self) -> bool {
        match load_and_reflect(&self.scene_path, &self.base_dir, self.inspect_node.as_ref()) {
            Ok((graph, compiled, reflected)) => {
                self.total_frames = graph
                    .scene
                    .fps
                    .frame_count(graph.scene.duration)
                    .map_or(1, |n| n.max(1));
                self.frame = self.frame.min(self.total_frames.saturating_sub(1));
                if graph.node(&self.selected_node).is_none() {
                    self.selected_node = graph.output.clone();
                }
                self.graph = graph;
                self.compiled = compiled;
                self.reflected = reflected;
                self.file_stamps = collect_stamps(&watched_files(
                    &self.scene_path,
                    &self.base_dir,
                    &self.graph,
                ));
                self.last_error = None;
                self.dirty = false;
                self.scene_revision = self.scene_revision.wrapping_add(1);
                true
            }
            Err(err) => {
                self.last_error = Some(format!("{err:#}"));
                true
            }
        }
    }

    /// Evaluates the current effective value for `field_name` on shader `node_id`.
    pub fn effective_param(
        &self,
        node_id: &NodeId,
        field_name: &str,
    ) -> Option<(ParamValue, bool)> {
        let node = self.graph.node(node_id)?;
        let NodeKind::Shader { params, .. } = &node.kind else {
            return None;
        };
        if let Some(expr) = params.get(field_name) {
            let animated = !matches!(expr, ParamExpr::Const(_));
            return Some((expr.eval(self.current_sample().seconds()), animated));
        }
        let refl = self.reflected.get(node_id)?;
        let field = refl
            .uniform_block
            .as_ref()?
            .fields
            .iter()
            .find(|f| f.name == field_name)?;
        if let Some(def) = field.default {
            return Some((def, false));
        }
        let fallback = match field.ty {
            sheaf_graph::ParamType::Float => ParamValue::Float(0.0),
            sheaf_graph::ParamType::Int => ParamValue::Int(0),
            sheaf_graph::ParamType::Uint => ParamValue::Uint(0),
            sheaf_graph::ParamType::Bool => ParamValue::Bool(false),
            sheaf_graph::ParamType::Vec2 => ParamValue::Vec2([0.0; 2]),
            sheaf_graph::ParamType::Vec3 => ParamValue::Vec3([0.0; 3]),
            sheaf_graph::ParamType::Vec4 => ParamValue::Vec4([0.0; 4]),
            sheaf_graph::ParamType::Color => ParamValue::Color([0.0; 4]),
        };
        Some((fallback, false))
    }

    pub fn adjust_shader_param(&mut self, node_id: &NodeId, field_name: &str, step_dir: f32) {
        let range = self
            .reflected
            .get(node_id)
            .and_then(|r| r.uniform_block.as_ref())
            .and_then(|b| b.fields.iter().find(|f| f.name == field_name))
            .and_then(|f| f.range);

        let Some((cur, _)) = self.effective_param(node_id, field_name) else {
            return;
        };
        let Some(node) = self.graph.nodes.iter_mut().find(|n| &n.id == node_id) else {
            return;
        };
        let NodeKind::Shader { params, .. } = &mut node.kind else {
            return;
        };

        let next = match cur {
            ParamValue::Float(v) => {
                let delta = range.map_or(0.1, |(lo, hi)| (hi - lo) / 20.0) * step_dir;
                let mut val = v + delta;
                if let Some((lo, hi)) = range {
                    val = val.clamp(lo, hi);
                }
                ParamValue::Float(val)
            }
            ParamValue::Int(v) => ParamValue::Int(v + step_dir.signum() as i32),
            ParamValue::Uint(v) => {
                let next = (v as i64 + step_dir.signum() as i64).max(0) as u32;
                ParamValue::Uint(next)
            }
            ParamValue::Bool(v) => ParamValue::Bool(!v),
            other => other,
        };
        params.insert(field_name.to_string(), ParamExpr::Const(next));
        self.dirty = true;
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    pub fn save_scene(&mut self) {
        let formatted = dsl::format_graph(&self.graph);
        match std::fs::write(&self.scene_path, formatted) {
            Ok(()) => {
                self.dirty = false;
                self.last_error = None;
                self.file_stamps = collect_stamps(&watched_files(
                    &self.scene_path,
                    &self.base_dir,
                    &self.graph,
                ));
                self.save_layout();
            }
            Err(err) => {
                self.last_error = Some(format!("save failed: {err}"));
            }
        }
    }

    fn layout_path(&self) -> PathBuf {
        let mut os = self.scene_path.as_os_str().to_os_string();
        os.push(".layout");
        PathBuf::from(os)
    }

    fn save_layout(&self) {
        let layout = StudioLayout {
            selected_node: Some(self.selected_node.0.clone()),
            inspect_node: self.inspect_node.as_ref().map(|n| n.0.clone()),
            frame: self.frame,
        };
        if let Ok(json) = serde_json::to_string_pretty(&layout) {
            let _ = std::fs::write(self.layout_path(), json);
        }
    }

    fn load_layout(&mut self) {
        let Ok(raw) = std::fs::read_to_string(self.layout_path()) else {
            return;
        };
        let Ok(layout) = serde_json::from_str::<StudioLayout>(&raw) else {
            return;
        };
        if let Some(sel) = layout.selected_node {
            let id = NodeId(sel);
            if self.graph.node(&id).is_some() {
                self.selected_node = id;
            }
        }
        if let Some(ins) = layout.inspect_node {
            let id = NodeId(ins);
            if self.graph.node(&id).is_some() {
                self.set_inspect_node(Some(id));
            }
        }
        self.frame = layout.frame.min(self.total_frames.saturating_sub(1));
    }
}

fn load_and_reflect(
    scene_path: &Path,
    base_dir: &Path,
    inspect_node: Option<&NodeId>,
) -> Result<(Graph, CompiledGraph, HashMap<NodeId, ReflectedShader>)> {
    let src = std::fs::read_to_string(scene_path)
        .with_context(|| format!("read {}", scene_path.display()))?;
    let graph = dsl::parse_str(&src).context("parse .sheaf DSL")?;
    let target = inspect_node.filter(|id| graph.node(id).is_some());
    let compiled = validate::compile(&graph, target)?;

    let mut reflected = HashMap::new();
    for node in &graph.nodes {
        if let NodeKind::Shader {
            path,
            entry,
            inputs,
            ..
        } = &node.kind
        {
            let full_path = base_dir.join(path);
            let wgsl = std::fs::read_to_string(&full_path)
                .with_context(|| format!("read WGSL {}", full_path.display()))?;
            let refl = reflect_wgsl(&wgsl, entry.as_deref())
                .with_context(|| format!("reflect `{}` ({})", node.id, full_path.display()))?;
            validate_shader_wires(node.id.as_str(), inputs, &refl)?;
            reflected.insert(node.id.clone(), refl);
        }
    }

    Ok((graph, compiled, reflected))
}

fn watched_files(scene_path: &Path, base_dir: &Path, graph: &Graph) -> Vec<PathBuf> {
    let mut paths = vec![scene_path.to_path_buf()];
    for node in &graph.nodes {
        if let NodeKind::Shader { path, .. } | NodeKind::Overlay { path, .. } = &node.kind {
            paths.push(base_dir.join(path));
        }
    }
    paths
}

fn collect_stamps(paths: &[PathBuf]) -> HashMap<PathBuf, (SystemTime, u64)> {
    let mut map = HashMap::new();
    for p in paths {
        if let Ok(meta) = std::fs::metadata(p)
            && let Ok(mtime) = meta.modified()
        {
            map.insert(p.clone(), (mtime, meta.len()));
        }
    }
    map
}
