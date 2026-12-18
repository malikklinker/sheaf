//! Application state, hot-reload watcher, undo/redo history, non-destructive
//! animation curve editing, and sidecar `.layout` + `.tracks.json` persistence.

use crate::audio_rt::StudioAudio;
use crate::theme::StudioTheme;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sheaf_engine::{
    PoolStats, ReflectedShader, load_graph, reflect_wgsl, save_track_store, track_store_path,
    validate_shader_wires,
};
use sheaf_graph::{
    BlendMode, CompiledGraph, CurveKey, ExecutionMode, FCurve, Graph, HandleMode, Interp, NodeId,
    NodeKind, ParamExpr, ParamValue, Sample, TextAlign, Track, TrackId, TrackKind, dsl, validate,
};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const MAX_UNDO: usize = 64;
pub const GRAPH_CARD_W: f32 = 128.0;
pub const GRAPH_CARD_H: f32 = 44.0;

fn default_preview_scale() -> f32 {
    1.0
}

/// Which bottom studio drawer panel is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnimDrawerMode {
    #[default]
    Collapsed,
    Graph,
    Dopesheet,
    Curve,
}

impl AnimDrawerMode {
    pub fn from_name(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "graph" | "nodes" | "dag" => Self::Graph,
            "dopesheet" | "dope" => Self::Dopesheet,
            "curve" | "fcurve" => Self::Curve,
            _ => Self::Collapsed,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Collapsed => Self::Graph,
            Self::Graph => Self::Dopesheet,
            Self::Dopesheet => Self::Curve,
            Self::Curve => Self::Collapsed,
        }
    }
}

/// Identifies any editable/keyframeable scalar parameter in the Inspector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeParamTarget {
    Shader(String),
    TypstScale,
    TypstOpacity,
    TypstReveal,
    TextSize,
    TextOpacity,
    TextReveal,
    OverlayScale,
    OverlayOpacity,
    CompositeOpacity(usize),
}

impl NodeParamTarget {
    fn track_suffix(&self) -> String {
        match self {
            Self::Shader(name) => name.clone(),
            Self::TypstScale | Self::OverlayScale => "scale".to_string(),
            Self::TypstOpacity | Self::TextOpacity | Self::OverlayOpacity => "opacity".to_string(),
            Self::TypstReveal | Self::TextReveal => "reveal".to_string(),
            Self::TextSize => "size".to_string(),
            Self::CompositeOpacity(idx) => format!("layer{idx}_opacity"),
        }
    }
}

/// Active interactive target on the F-curve graph canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveDragTarget {
    Key(usize),
    InHandle(usize),
    OutHandle(usize),
}

#[derive(Clone)]
struct GraphSnapshot {
    graph: Graph,
    selected_node: NodeId,
    selected_track: Option<TrackId>,
    selected_key: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct StudioLayout {
    selected_node: Option<String>,
    inspect_node: Option<String>,
    frame: u64,
    #[serde(default)]
    drawer_mode: AnimDrawerMode,
    #[serde(default)]
    selected_track: Option<String>,
    #[serde(default = "default_preview_scale")]
    preview_scale: f32,
    #[serde(default)]
    node_positions: HashMap<String, [f32; 2]>,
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
    pub preview_scale: f32,

    pub selected_node: NodeId,
    /// `None` renders `graph.output`; `Some(id)` routes that intermediate pass to the viewport.
    pub inspect_node: Option<NodeId>,
    pub theme: StudioTheme,

    pub drawer_mode: AnimDrawerMode,
    pub selected_track: Option<TrackId>,
    pub selected_key: Option<usize>,
    pub drag_target: Option<CurveDragTarget>,
    pub node_positions: HashMap<NodeId, [f32; 2]>,
    graph_drag_origin: Option<(NodeId, [f32; 2])>,
    pub switch_overrides: HashMap<NodeId, Option<usize>>,
    pub audio: StudioAudio,

    pub last_pool_stats: PoolStats,
    pub last_pass_count: usize,
    pub last_error: Option<String>,
    pub dirty: bool,
    /// Incremented whenever the scene should be re-rendered on the GPU (scrub, param edit, reload).
    pub scene_revision: u64,

    undo_stack: Vec<GraphSnapshot>,
    redo_stack: Vec<GraphSnapshot>,
    in_drag_undo: bool,
    last_poll: Instant,
    file_stamps: HashMap<PathBuf, (SystemTime, u64)>,
}

impl StudioState {
    pub fn load(
        scene_path: PathBuf,
        initial_frame: Option<u64>,
        initial_node: Option<NodeId>,
        theme_choice: Option<&str>,
        drawer_override: Option<&str>,
        scale_override: Option<f32>,
    ) -> Result<Self> {
        let base_dir = scene_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let (graph, compiled, reflected) = load_and_reflect(&scene_path, &base_dir, None)?;
        let total_frames = graph.scene.fps.frame_count(graph.scene.duration)?.max(1);
        let selected_node = graph.output.clone();
        let selected_track = graph.tracks.keys().next().cloned();
        let file_stamps = collect_stamps(&watched_files(&scene_path, &base_dir, &graph));
        let theme = StudioTheme::load(theme_choice);

        let mut audio = StudioAudio::default();
        let audio_err = audio.load_from_graph(&graph, &base_dir).err();
        if graph.scene.mode == ExecutionMode::Stateful {
            audio.refresh_input_devices();
        }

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
            preview_scale: 1.0,
            selected_node,
            inspect_node: None,
            theme,
            drawer_mode: AnimDrawerMode::Collapsed,
            selected_track,
            selected_key: Some(0),
            drag_target: None,
            node_positions: HashMap::new(),
            graph_drag_origin: None,
            switch_overrides: HashMap::new(),
            audio,
            last_pool_stats: PoolStats::default(),
            last_pass_count: 0,
            last_error: audio_err.map(|e| format!("{e:#}")),
            dirty: false,
            scene_revision: 1,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            in_drag_undo: false,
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
        if let Some(drawer) = drawer_override {
            state.drawer_mode = AnimDrawerMode::from_name(drawer);
        }
        if let Some(scale) = scale_override {
            state.preview_scale = scale.clamp(0.25, 1.0);
        }
        state.ensure_graph_layout();
        state.clamp_selected_track_and_key();
        Ok(state)
    }

    pub fn current_sample(&self) -> Sample {
        self.graph.scene.fps.sample(self.frame)
    }

    fn snap_tolerance(&self) -> f64 {
        (0.65 / self.graph.scene.fps.as_f64()).max(1e-3)
    }

    fn push_undo(&mut self) {
        if self.undo_stack.len() >= MAX_UNDO {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(GraphSnapshot {
            graph: self.graph.clone(),
            selected_node: self.selected_node.clone(),
            selected_track: self.selected_track.clone(),
            selected_key: self.selected_key,
        });
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(GraphSnapshot {
            graph: self.graph.clone(),
            selected_node: self.selected_node.clone(),
            selected_track: self.selected_track.clone(),
            selected_key: self.selected_key,
        });
        self.restore_snapshot(prev);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(GraphSnapshot {
            graph: self.graph.clone(),
            selected_node: self.selected_node.clone(),
            selected_track: self.selected_track.clone(),
            selected_key: self.selected_key,
        });
        self.restore_snapshot(next);
        true
    }

    fn restore_snapshot(&mut self, snap: GraphSnapshot) {
        self.graph = snap.graph;
        self.selected_node = snap.selected_node;
        self.selected_track = snap.selected_track;
        self.selected_key = snap.selected_key;
        self.ensure_graph_layout();
        self.clamp_selected_track_and_key();
        if let Ok(compiled) = validate::compile(&self.graph, self.inspect_node.as_ref()) {
            self.compiled = compiled;
        }
        self.dirty = true;
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    fn clamp_selected_track_and_key(&mut self) {
        if let Some(tid) = &self.selected_track {
            if !self.graph.tracks.contains_key(tid) {
                self.selected_track = self.graph.tracks.keys().next().cloned();
            }
        } else {
            self.selected_track = self.graph.tracks.keys().next().cloned();
        }
        if let Some(track) = self
            .selected_track
            .as_ref()
            .and_then(|t| self.graph.tracks.get(t))
        {
            match &track.kind {
                TrackKind::Curve(c) => {
                    if c.keys.is_empty() {
                        self.selected_key = None;
                    } else if self.selected_key.is_none_or(|k| k >= c.keys.len()) {
                        self.selected_key = Some(0);
                    }
                }
                TrackKind::Sampled(_) => self.selected_key = None,
            }
        } else {
            self.selected_key = None;
        }
    }

    pub fn set_frame(&mut self, frame: u64) {
        let clamped = frame.min(self.total_frames.saturating_sub(1));
        if self.frame != clamped {
            self.frame = clamped;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn set_frame_normalized(&mut self, frac: f32) {
        self.playing = false;
        let max_frame = self.total_frames.saturating_sub(1);
        let target = (frac.clamp(0.0, 1.0) * max_frame as f32).round() as u64;
        self.set_frame(target);
    }

    pub fn cycle_theme(&mut self) {
        self.theme = self.theme.next_preset();
    }

    pub fn toggle_preview_scale(&mut self) {
        self.preview_scale = if self.preview_scale < 0.99 { 1.0 } else { 0.5 };
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    pub fn toggle_execution_mode(&mut self) {
        self.push_undo();
        self.graph.scene.mode = match self.graph.scene.mode {
            ExecutionMode::Timeline => {
                self.audio.refresh_input_devices();
                ExecutionMode::Stateful
            }
            ExecutionMode::Stateful => {
                self.switch_overrides.clear();
                self.audio.stop_live_input();
                ExecutionMode::Timeline
            }
        };
        self.dirty = true;
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    pub fn cycle_audio_input_device(&mut self) {
        match self.audio.cycle_input_device() {
            Ok(_) => {
                self.last_error = None;
                self.scene_revision = self.scene_revision.wrapping_add(1);
            }
            Err(err) => {
                self.last_error = Some(format!("audio device: {err:#}"));
            }
        }
    }

    pub fn toggle_live_audio(&mut self) {
        match self.audio.toggle_live_input() {
            Ok(active) => {
                if active && self.graph.scene.mode == ExecutionMode::Timeline {
                    self.graph.scene.mode = ExecutionMode::Stateful;
                }
                self.last_error = None;
                self.scene_revision = self.scene_revision.wrapping_add(1);
            }
            Err(err) => {
                self.last_error = Some(format!("audio input: {err:#}"));
            }
        }
    }

    pub fn poll_live_audio(&mut self) -> bool {
        if self.graph.scene.mode == ExecutionMode::Stateful && self.audio.poll_live_input() {
            self.scene_revision = self.scene_revision.wrapping_add(1);
            return true;
        }
        false
    }

    pub fn sync_audio_playback(&mut self) {
        let t = self.current_sample().seconds();
        self.audio.sync_playback(self.playing, t);
    }

    pub fn set_switch_override(&mut self, node_id: &NodeId, case_idx: Option<usize>) {
        if case_idx.is_some() && self.graph.scene.mode == ExecutionMode::Timeline {
            self.graph.scene.mode = ExecutionMode::Stateful;
        }
        self.switch_overrides.insert(node_id.clone(), case_idx);
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    /// Active branch index for a [`NodeKind::Switch`] at the current playhead/override state.
    pub fn resolved_switch_index(&self, node_id: &NodeId) -> Option<usize> {
        let node = self.graph.node(node_id)?;
        let NodeKind::Switch {
            selector, cases, ..
        } = &node.kind
        else {
            return None;
        };
        if self.graph.scene.mode == ExecutionMode::Stateful
            && let Some(Some(ov)) = self.switch_overrides.get(node_id)
            && *ov < cases.len()
        {
            return Some(*ov);
        }
        let val = selector.eval_with_tracks(self.current_sample().seconds(), &self.graph.tracks);
        let raw_idx = match val {
            ParamValue::Int(i) => i,
            ParamValue::Uint(u) => i32::try_from(u).unwrap_or(-1),
            ParamValue::Float(f) => f.round() as i32,
            ParamValue::Bool(b) => i32::from(b),
            _ => -1,
        };
        usize::try_from(raw_idx).ok().filter(|&i| i < cases.len())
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
                self.last_error = Some(format!("{err:#}"));
                true
            }
        }
    }

    /// Ensures every node in `self.graph` has a position in `self.node_positions`.
    pub fn ensure_graph_layout(&mut self) {
        let valid: std::collections::HashSet<&NodeId> =
            self.graph.nodes.iter().map(|n| &n.id).collect();
        self.node_positions.retain(|id, _| valid.contains(id));
        for (id, pos) in compute_auto_graph_layout(&self.graph) {
            self.node_positions.entry(id).or_insert(pos);
        }
    }

    /// Recomputes topological DAG columns and persists the clean layout.
    pub fn reset_graph_layout(&mut self) {
        self.node_positions = compute_auto_graph_layout(&self.graph);
        self.save_layout();
    }

    /// Handles click-to-select, double-click inspect toggle, and drag-to-reposition on DAG cards.
    pub fn drag_graph_node(
        &mut self,
        node_id: &NodeId,
        phase: rune::Phase,
        cancelled: bool,
        dx: f32,
        dy: f32,
        clicks: u32,
    ) {
        match phase {
            rune::Phase::Down => {
                self.selected_node = node_id.clone();
                if clicks >= 2 {
                    if self.inspect_node.as_ref() == Some(node_id) || node_id == &self.graph.output
                    {
                        self.set_inspect_node(None);
                    } else {
                        self.set_inspect_node(Some(node_id.clone()));
                    }
                }
                let origin = self
                    .node_positions
                    .get(node_id)
                    .copied()
                    .unwrap_or([22.0, 22.0]);
                self.graph_drag_origin = Some((node_id.clone(), origin));
            }
            rune::Phase::Move => {
                if let Some((drag_id, origin)) = &self.graph_drag_origin
                    && drag_id == node_id
                    && dx.hypot(dy) > 2.5
                {
                    self.node_positions.insert(
                        node_id.clone(),
                        [(origin[0] + dx).max(10.0), (origin[1] + dy).max(10.0)],
                    );
                }
            }
            rune::Phase::Up => {
                if let Some((drag_id, origin)) = self.graph_drag_origin.take()
                    && &drag_id == node_id
                {
                    if cancelled {
                        self.node_positions.insert(drag_id, origin);
                    } else if dx.hypot(dy) > 2.5 {
                        self.node_positions.insert(
                            drag_id,
                            [(origin[0] + dx).max(10.0), (origin[1] + dy).max(10.0)],
                        );
                        self.save_layout();
                    }
                }
            }
        }
    }

    fn get_node_param_expr(&self, node_id: &NodeId, target: &NodeParamTarget) -> Option<ParamExpr> {
        let node = self.graph.node(node_id)?;
        match (&node.kind, target) {
            (NodeKind::Shader { params, .. }, NodeParamTarget::Shader(name)) => {
                params.get(name).cloned()
            }
            (NodeKind::Typst { scale, .. }, NodeParamTarget::TypstScale) => Some(scale.clone()),
            (NodeKind::Typst { opacity, .. }, NodeParamTarget::TypstOpacity) => {
                Some(opacity.clone())
            }
            (NodeKind::Typst { reveal, .. }, NodeParamTarget::TypstReveal) => Some(reveal.clone()),
            (NodeKind::Text { size, .. }, NodeParamTarget::TextSize) => Some(size.clone()),
            (NodeKind::Text { opacity, .. }, NodeParamTarget::TextOpacity) => Some(opacity.clone()),
            (NodeKind::Text { reveal, .. }, NodeParamTarget::TextReveal) => Some(reveal.clone()),
            (NodeKind::Overlay { scale, .. }, NodeParamTarget::OverlayScale) => Some(scale.clone()),
            (NodeKind::Overlay { opacity, .. }, NodeParamTarget::OverlayOpacity) => {
                Some(opacity.clone())
            }
            (NodeKind::Composite { layers, .. }, NodeParamTarget::CompositeOpacity(idx)) => {
                layers.get(*idx).map(|l| l.opacity.clone())
            }
            _ => None,
        }
    }

    fn set_node_param_expr(&mut self, node_id: &NodeId, target: &NodeParamTarget, expr: ParamExpr) {
        let Some(node) = self.graph.nodes.iter_mut().find(|n| &n.id == node_id) else {
            return;
        };
        match (&mut node.kind, target) {
            (NodeKind::Shader { params, .. }, NodeParamTarget::Shader(name)) => {
                params.insert(name.clone(), expr);
            }
            (NodeKind::Typst { scale, .. }, NodeParamTarget::TypstScale) => *scale = expr,
            (NodeKind::Typst { opacity, .. }, NodeParamTarget::TypstOpacity) => *opacity = expr,
            (NodeKind::Typst { reveal, .. }, NodeParamTarget::TypstReveal) => *reveal = expr,
            (NodeKind::Text { size, .. }, NodeParamTarget::TextSize) => *size = expr,
            (NodeKind::Text { opacity, .. }, NodeParamTarget::TextOpacity) => *opacity = expr,
            (NodeKind::Text { reveal, .. }, NodeParamTarget::TextReveal) => *reveal = expr,
            (NodeKind::Overlay { scale, .. }, NodeParamTarget::OverlayScale) => *scale = expr,
            (NodeKind::Overlay { opacity, .. }, NodeParamTarget::OverlayOpacity) => *opacity = expr,
            (NodeKind::Composite { layers, .. }, NodeParamTarget::CompositeOpacity(idx)) => {
                if let Some(layer) = layers.get_mut(*idx) {
                    layer.opacity = expr;
                }
            }
            _ => {}
        }
    }

    pub fn node_param_range(
        &self,
        node_id: &NodeId,
        target: &NodeParamTarget,
    ) -> Option<(f32, f32)> {
        match target {
            NodeParamTarget::Shader(name) => self
                .reflected
                .get(node_id)
                .and_then(|r| r.uniform_block.as_ref())
                .and_then(|b| b.fields.iter().find(|f| &f.name == name))
                .and_then(|f| f.range),
            NodeParamTarget::TypstScale | NodeParamTarget::OverlayScale => Some((0.1, 3.0)),
            NodeParamTarget::TypstOpacity
            | NodeParamTarget::TypstReveal
            | NodeParamTarget::TextOpacity
            | NodeParamTarget::TextReveal
            | NodeParamTarget::OverlayOpacity
            | NodeParamTarget::CompositeOpacity(_) => Some((0.0, 1.0)),
            NodeParamTarget::TextSize => Some((12.0, 160.0)),
        }
    }

    /// Evaluates the current effective value for any inspectable node parameter.
    pub fn effective_node_param(
        &self,
        node_id: &NodeId,
        target: &NodeParamTarget,
    ) -> Option<(ParamValue, bool)> {
        if let Some(expr) = self.get_node_param_expr(node_id, target) {
            let animated = !matches!(expr, ParamExpr::Const(_));
            return Some((
                expr.eval_with_tracks(self.current_sample().seconds(), &self.graph.tracks),
                animated,
            ));
        }
        let NodeParamTarget::Shader(field_name) = target else {
            return None;
        };
        let refl = self.reflected.get(node_id)?;
        let field = refl
            .uniform_block
            .as_ref()?
            .fields
            .iter()
            .find(|f| &f.name == field_name)?;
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

    /// Keyframe state for any node parameter: `None` if non-scalar,
    /// or `Some((is_track, on_key_now, is_sampled, track_id))`.
    pub fn node_param_anim_state(
        &self,
        node_id: &NodeId,
        target: &NodeParamTarget,
    ) -> Option<(bool, bool, bool, Option<TrackId>)> {
        let (val, _) = self.effective_node_param(node_id, target)?;
        val.as_f32()?;
        let t = self.current_sample().seconds();
        let tol = self.snap_tolerance();
        match self.get_node_param_expr(node_id, target) {
            Some(ParamExpr::Track(tid)) => {
                let on_key = self
                    .graph
                    .tracks
                    .get(&tid)
                    .is_some_and(|tr| match &tr.kind {
                        TrackKind::Curve(c) => c.keys.iter().any(|k| (k.time - t).abs() <= tol),
                        TrackKind::Sampled(_) => false,
                    });
                let sampled = self
                    .graph
                    .tracks
                    .get(&tid)
                    .is_some_and(|tr| matches!(tr.kind, TrackKind::Sampled(_)));
                Some((true, on_key, sampled, Some(tid)))
            }
            Some(ParamExpr::Curve(c)) => {
                let on_key = c.keys.iter().any(|k| (k.time - t).abs() <= tol);
                Some((true, on_key, false, None))
            }
            Some(ParamExpr::Anim { .. } | ParamExpr::Keyframes(_)) => {
                Some((true, false, false, None))
            }
            _ => Some((false, false, false, None)),
        }
    }

    /// Promotes or toggles a keyframe at the current playhead without destroying curves.
    pub fn toggle_node_param_keyframe(&mut self, node_id: &NodeId, target: &NodeParamTarget) {
        let Some((cur, _)) = self.effective_node_param(node_id, target) else {
            return;
        };
        let Some(cur_f32) = cur.as_f32() else {
            return;
        };
        let t = self.current_sample().seconds();
        let tol = self.snap_tolerance();
        let existing = self.get_node_param_expr(node_id, target);

        self.push_undo();
        match existing {
            Some(ParamExpr::Track(tid)) => {
                let mut clear_to_const = false;
                if let Some(track) = self.graph.tracks.get_mut(&tid) {
                    match &mut track.kind {
                        TrackKind::Curve(curve) => {
                            if let Some(pos) =
                                curve.keys.iter().position(|k| (k.time - t).abs() <= tol)
                            {
                                curve.remove_key(pos);
                                if curve.keys.is_empty() {
                                    clear_to_const = true;
                                } else {
                                    self.selected_key =
                                        Some(pos.min(curve.keys.len().saturating_sub(1)));
                                }
                            } else {
                                let idx = curve.upsert_key(t, cur_f32, tol);
                                self.selected_key = Some(idx);
                            }
                        }
                        TrackKind::Sampled(_) => {
                            self.selected_track = Some(tid);
                            self.selected_key = None;
                            if self.drawer_mode == AnimDrawerMode::Collapsed {
                                self.drawer_mode = AnimDrawerMode::Curve;
                            }
                            return;
                        }
                    }
                }
                self.selected_track = Some(tid);
                if clear_to_const {
                    self.set_node_param_expr(node_id, target, ParamExpr::Const(cur));
                }
            }
            Some(expr) if !matches!(expr, ParamExpr::Const(_)) => {
                let mut curve = FCurve::from_param_expr(&expr)
                    .unwrap_or_else(|| FCurve::new(vec![CurveKey::new(t, cur_f32)]));
                let idx = curve.upsert_key(t, cur_f32, tol);
                let tid = self.unique_track_id(&format!("{}_{}", node_id.0, target.track_suffix()));
                self.graph.tracks.insert(
                    tid.clone(),
                    Track {
                        id: tid.clone(),
                        kind: TrackKind::Curve(curve),
                    },
                );
                self.set_node_param_expr(node_id, target, ParamExpr::Track(tid.clone()));
                self.selected_track = Some(tid);
                self.selected_key = Some(idx);
            }
            _ => {
                let curve = FCurve::new(vec![CurveKey::new(t, cur_f32)]);
                let tid = self.unique_track_id(&format!("{}_{}", node_id.0, target.track_suffix()));
                self.graph.tracks.insert(
                    tid.clone(),
                    Track {
                        id: tid.clone(),
                        kind: TrackKind::Curve(curve),
                    },
                );
                self.set_node_param_expr(node_id, target, ParamExpr::Track(tid.clone()));
                self.selected_track = Some(tid);
                self.selected_key = Some(0);
            }
        }
        if self.drawer_mode == AnimDrawerMode::Collapsed {
            self.drawer_mode = AnimDrawerMode::Curve;
        }
        self.dirty = true;
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    fn unique_track_id(&self, base: &str) -> TrackId {
        let mut candidate = base.to_string();
        let mut n = 2usize;
        while self.graph.tracks.contains_key(&TrackId(candidate.clone())) {
            candidate = format!("{base}_{n}");
            n += 1;
        }
        TrackId(candidate)
    }

    pub fn adjust_node_param(&mut self, node_id: &NodeId, target: &NodeParamTarget, step_dir: f32) {
        let range = self.node_param_range(node_id, target);
        let Some((cur, _)) = self.effective_node_param(node_id, target) else {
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
        self.push_undo();
        self.apply_param_value_non_destructive(node_id, target, next);
    }

    /// Sets a bounded scalar node parameter continuously from `[0.0, 1.0]` without clobbering curves.
    pub fn set_node_param_normalized_drag(
        &mut self,
        node_id: &NodeId,
        target: &NodeParamTarget,
        frac: f32,
        phase: rune::Phase,
    ) {
        if phase == rune::Phase::Up && self.in_drag_undo {
            self.in_drag_undo = false;
        }
        if phase == rune::Phase::Down && !self.in_drag_undo {
            self.push_undo();
            self.in_drag_undo = true;
        }
        let frac = frac.clamp(0.0, 1.0);
        let Some((lo, hi)) = self.node_param_range(node_id, target) else {
            return;
        };

        let Some((cur, _)) = self.effective_node_param(node_id, target) else {
            return;
        };
        let val = lo + (hi - lo) * frac;
        let next = match cur {
            ParamValue::Float(_) => ParamValue::Float(val),
            ParamValue::Int(_) => ParamValue::Int(val.round() as i32),
            ParamValue::Uint(_) => ParamValue::Uint(val.round().max(0.0) as u32),
            other => other,
        };
        self.apply_param_value_non_destructive(node_id, target, next);
    }

    fn apply_param_value_non_destructive(
        &mut self,
        node_id: &NodeId,
        target: &NodeParamTarget,
        next: ParamValue,
    ) {
        let t = self.current_sample().seconds();
        let tol = self.snap_tolerance();
        let current_expr = self.get_node_param_expr(node_id, target);

        match (current_expr, next.as_f32()) {
            (Some(ParamExpr::Track(tid)), Some(v)) => {
                if let Some(track) = self.graph.tracks.get_mut(&tid) {
                    if let TrackKind::Curve(curve) = &mut track.kind {
                        let idx = curve.upsert_key(t, v, tol);
                        self.selected_track = Some(tid);
                        self.selected_key = Some(idx);
                    } else {
                        self.selected_track = Some(tid);
                    }
                }
            }
            (
                Some(
                    expr @ (ParamExpr::Curve(_) | ParamExpr::Anim { .. } | ParamExpr::Keyframes(_)),
                ),
                Some(v),
            ) => {
                let mut curve = FCurve::from_param_expr(&expr)
                    .unwrap_or_else(|| FCurve::new(vec![CurveKey::new(t, v)]));
                let idx = curve.upsert_key(t, v, tol);
                let tid = self.unique_track_id(&format!("{}_{}", node_id.0, target.track_suffix()));
                self.graph.tracks.insert(
                    tid.clone(),
                    Track {
                        id: tid.clone(),
                        kind: TrackKind::Curve(curve),
                    },
                );
                self.set_node_param_expr(node_id, target, ParamExpr::Track(tid.clone()));
                self.selected_track = Some(tid);
                self.selected_key = Some(idx);
            }
            _ => {
                self.set_node_param_expr(node_id, target, ParamExpr::Const(next));
            }
        }
        self.dirty = true;
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    pub fn set_node_align(&mut self, node_id: &NodeId, align: TextAlign) {
        let can_set = self
            .graph
            .node(node_id)
            .is_some_and(|n| matches!(n.kind, NodeKind::Text { .. } | NodeKind::Typst { .. }));
        if !can_set {
            return;
        }
        self.push_undo();
        if let Some(node) = self.graph.nodes.iter_mut().find(|n| &n.id == node_id) {
            match &mut node.kind {
                NodeKind::Text { align: a, .. } | NodeKind::Typst { align: a, .. } => *a = align,
                _ => return,
            }
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn cycle_composite_blend(&mut self, node_id: &NodeId, layer_idx: usize) {
        let can_cycle = self.graph.node(node_id).is_some_and(
            |n| matches!(&n.kind, NodeKind::Composite { layers, .. } if layer_idx < layers.len()),
        );
        if !can_cycle {
            return;
        }
        self.push_undo();
        if let Some(node) = self.graph.nodes.iter_mut().find(|n| &n.id == node_id)
            && let NodeKind::Composite { layers, .. } = &mut node.kind
            && let Some(layer) = layers.get_mut(layer_idx)
        {
            layer.blend = match layer.blend {
                BlendMode::Over => BlendMode::Add,
                BlendMode::Add => BlendMode::Multiply,
                BlendMode::Multiply => BlendMode::Screen,
                BlendMode::Screen => BlendMode::Over,
            };
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn selected_track_ref(&self) -> Option<&Track> {
        self.selected_track
            .as_ref()
            .and_then(|id| self.graph.tracks.get(id))
    }

    pub fn set_selected_key_interp(&mut self, interp: Interp) {
        let Some(tid) = self.selected_track.clone() else {
            return;
        };
        let Some(kidx) = self.selected_key else {
            return;
        };
        self.push_undo();
        if let Some(track) = self.graph.tracks.get_mut(&tid)
            && let TrackKind::Curve(curve) = &mut track.kind
            && let Some(key) = curve.keys.get_mut(kidx)
        {
            key.interp = interp;
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn set_selected_key_handle_mode(&mut self, mode: HandleMode) {
        let Some(tid) = self.selected_track.clone() else {
            return;
        };
        let Some(kidx) = self.selected_key else {
            return;
        };
        self.push_undo();
        if let Some(track) = self.graph.tracks.get_mut(&tid)
            && let TrackKind::Curve(curve) = &mut track.kind
            && kidx < curve.keys.len()
        {
            let (in_h, out_h) = curve.effective_handles(kidx);
            if matches!(mode, HandleMode::Aligned | HandleMode::Free)
                && matches!(
                    curve.keys[kidx].handle_mode,
                    HandleMode::Auto
                        | HandleMode::Vector
                        | HandleMode::EaseIn
                        | HandleMode::EaseOut
                        | HandleMode::EaseInOut
                )
            {
                curve.keys[kidx].in_handle = in_h;
                curve.keys[kidx].out_handle = out_h;
            }
            curve.keys[kidx].handle_mode = mode;
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
        }
    }

    pub fn delete_selected_key(&mut self) -> bool {
        let Some(tid) = self.selected_track.clone() else {
            return false;
        };
        let Some(kidx) = self.selected_key else {
            return false;
        };
        let can_delete = self
            .graph
            .tracks
            .get(&tid)
            .is_some_and(|tr| match &tr.kind {
                TrackKind::Curve(c) => c.keys.len() > 1 && kidx < c.keys.len(),
                TrackKind::Sampled(_) => false,
            });
        if !can_delete {
            return false;
        }
        self.push_undo();
        if let Some(track) = self.graph.tracks.get_mut(&tid)
            && let TrackKind::Curve(curve) = &mut track.kind
            && curve.remove_key(kidx)
        {
            self.selected_key = Some(kidx.min(curve.keys.len().saturating_sub(1)));
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
            return true;
        }
        false
    }

    pub fn add_key_at_playhead(&mut self) -> bool {
        let Some(tid) = self.selected_track.clone() else {
            return false;
        };
        let t = self.current_sample().seconds();
        let tol = self.snap_tolerance();
        self.push_undo();
        if let Some(track) = self.graph.tracks.get_mut(&tid)
            && let TrackKind::Curve(curve) = &mut track.kind
        {
            let v = curve.eval(t);
            let idx = curve.upsert_key(t, v, tol);
            self.selected_key = Some(idx);
            self.dirty = true;
            self.scene_revision = self.scene_revision.wrapping_add(1);
            return true;
        }
        false
    }

    pub fn dopesheet_lane_drag(&mut self, tid: TrackId, u: f32, phase: rune::Phase) {
        self.selected_track = Some(tid.clone());
        let dur = self.graph.scene.duration.max(1e-3);
        let target_t = f64::from(u.clamp(0.0, 1.0)) * dur;
        if phase == rune::Phase::Down
            && let Some(track) = self.graph.tracks.get(&tid)
            && let TrackKind::Curve(curve) = &track.kind
        {
            let snap_dt = (dur * 0.02).max(self.snap_tolerance());
            if let Some((idx, k)) = curve
                .keys
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (a.time - target_t)
                        .abs()
                        .total_cmp(&(b.time - target_t).abs())
                })
                .filter(|(_, k)| (k.time - target_t).abs() <= snap_dt)
            {
                self.selected_key = Some(idx);
                let target_frame = (k.time * self.graph.scene.fps.as_f64()).round().max(0.0) as u64;
                self.playing = false;
                self.set_frame(target_frame);
                return;
            }
        }
        self.set_frame_normalized(u);
    }

    /// Computes padded `[min_v, max_v]` display bounds for the selected track.
    pub fn track_display_bounds(&self, track: &Track) -> (f32, f32) {
        let (mut lo, mut hi) = track.value_bounds(self.graph.scene.duration);
        if let TrackKind::Curve(curve) = &track.kind {
            for (i, k) in curve.keys.iter().enumerate() {
                let (in_h, out_h) = curve.effective_handles(i);
                lo = lo.min(k.value + in_h[1]).min(k.value + out_h[1]);
                hi = hi.max(k.value + in_h[1]).max(k.value + out_h[1]);
            }
        }
        let span = (hi - lo).max(0.15);
        let pad = span * 0.14;
        (lo - pad, hi + pad)
    }

    /// Interactive pointer handler for the GPU F-curve canvas (`u, v_from_top` normalized in `[0,1]`).
    pub fn drag_curve_canvas(
        &mut self,
        phase: rune::Phase,
        cancelled: bool,
        u: f32,
        v_from_top: f32,
        canvas_w: f32,
        canvas_h: f32,
    ) {
        if cancelled {
            self.drag_target = None;
            return;
        }
        let Some(tid) = self.selected_track.clone() else {
            return;
        };
        let Some(track) = self.graph.tracks.get(&tid).cloned() else {
            return;
        };
        let dur = self.graph.scene.duration.max(1e-3);
        let (v_lo, v_hi) = self.track_display_bounds(&track);
        let v_span = (v_hi - v_lo).max(1e-4);

        let px_x = u.clamp(0.0, 1.0) * canvas_w.max(1.0);
        let px_y = v_from_top.clamp(0.0, 1.0) * canvas_h.max(1.0);
        let ptr_t = (u.clamp(0.0, 1.0) as f64) * dur;
        let ptr_val = v_lo + (1.0 - v_from_top.clamp(0.0, 1.0)) * v_span;

        let TrackKind::Curve(curve) = &track.kind else {
            // Read-only LUT track: dragging scrubs the timeline directly.
            self.set_frame_normalized(u.clamp(0.0, 1.0));
            return;
        };

        let to_px = |time: f64, val: f32| -> [f32; 2] {
            let nx = ((time / dur) as f32).clamp(0.0, 1.0) * canvas_w.max(1.0);
            let ny = (1.0 - ((val - v_lo) / v_span).clamp(0.0, 1.0)) * canvas_h.max(1.0);
            [nx, ny]
        };

        match phase {
            rune::Phase::Down => {
                // 1. Check tangent handles on currently selected key first.
                let mut hit: Option<CurveDragTarget> = None;
                if let Some(sel) = self.selected_key
                    && let Some(key) = curve.keys.get(sel)
                    && key.interp == Interp::Bezier
                {
                    let (in_h, out_h) = curve.effective_handles(sel);
                    let p_in = to_px(key.time + f64::from(in_h[0]), key.value + in_h[1]);
                    let p_out = to_px(key.time + f64::from(out_h[0]), key.value + out_h[1]);
                    let d_in = (px_x - p_in[0]).hypot(px_y - p_in[1]);
                    let d_out = (px_x - p_out[0]).hypot(px_y - p_out[1]);
                    if d_in <= 12.0 && d_in <= d_out {
                        hit = Some(CurveDragTarget::InHandle(sel));
                    } else if d_out <= 12.0 {
                        hit = Some(CurveDragTarget::OutHandle(sel));
                    }
                }

                // 2. Otherwise check keyframe diamonds.
                if hit.is_none() {
                    let mut best = (f32::INFINITY, None);
                    for (idx, k) in curve.keys.iter().enumerate() {
                        let pk = to_px(k.time, k.value);
                        let d = (px_x - pk[0]).hypot(px_y - pk[1]);
                        if d < best.0 {
                            best = (d, Some(idx));
                        }
                    }
                    if best.0 <= 15.0
                        && let Some(idx) = best.1
                    {
                        self.selected_key = Some(idx);
                        hit = Some(CurveDragTarget::Key(idx));
                    }
                }

                if hit.is_some() {
                    self.push_undo();
                    self.drag_target = hit;
                } else {
                    self.drag_target = None;
                    self.set_frame_normalized(u.clamp(0.0, 1.0));
                }
            }
            rune::Phase::Move | rune::Phase::Up => {
                let Some(target) = self.drag_target else {
                    if phase == rune::Phase::Move {
                        self.set_frame_normalized(u.clamp(0.0, 1.0));
                    }
                    return;
                };
                if let Some(track_mut) = self.graph.tracks.get_mut(&tid)
                    && let TrackKind::Curve(c) = &mut track_mut.kind
                {
                    match target {
                        CurveDragTarget::Key(idx) => {
                            let new_idx = c.move_key(idx, ptr_t.clamp(0.0, dur), ptr_val);
                            self.selected_key = Some(new_idx);
                            self.drag_target = Some(CurveDragTarget::Key(new_idx));
                        }
                        CurveDragTarget::InHandle(idx) => {
                            if let Some(k) = c.keys.get(idx) {
                                let dt = (ptr_t - k.time) as f32;
                                let dv = ptr_val - k.value;
                                c.set_handle(idx, false, dt, dv);
                            }
                        }
                        CurveDragTarget::OutHandle(idx) => {
                            if let Some(k) = c.keys.get(idx) {
                                let dt = (ptr_t - k.time) as f32;
                                let dv = ptr_val - k.value;
                                c.set_handle(idx, true, dt, dv);
                            }
                        }
                    }
                    self.dirty = true;
                    self.scene_revision = self.scene_revision.wrapping_add(1);
                }
                if phase == rune::Phase::Up {
                    self.drag_target = None;
                }
            }
        }
    }

    pub fn save_scene(&mut self) {
        let ext = self
            .scene_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("");

        let mut res = save_track_store(&self.scene_path, &self.graph);
        if res.is_ok() && ext.eq_ignore_ascii_case("sheaf") {
            let formatted = dsl::format_graph(&self.graph);
            res = std::fs::write(&self.scene_path, formatted)
                .with_context(|| format!("write {}", self.scene_path.display()));
        }

        match res {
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
                self.last_error = Some(format!("save failed: {err:#}"));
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
            drawer_mode: self.drawer_mode,
            selected_track: self.selected_track.as_ref().map(|t| t.0.clone()),
            preview_scale: self.preview_scale,
            node_positions: self
                .node_positions
                .iter()
                .map(|(id, &pos)| (id.0.clone(), pos))
                .collect(),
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
        self.drawer_mode = layout.drawer_mode;
        self.preview_scale = layout.preview_scale.clamp(0.25, 1.0);
        if let Some(tid) = layout.selected_track {
            let t = TrackId(tid);
            if self.graph.tracks.contains_key(&t) {
                self.selected_track = Some(t);
            }
        }
        self.node_positions = layout
            .node_positions
            .into_iter()
            .map(|(k, v)| (NodeId(k), v))
            .collect();
    }
}

fn compute_auto_graph_layout(graph: &Graph) -> HashMap<NodeId, [f32; 2]> {
    let n = graph.nodes.len();
    let mut positions = HashMap::with_capacity(n);
    if n == 0 {
        return positions;
    }

    let id_to_idx: HashMap<&NodeId, usize> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (&node.id, i))
        .collect();
    let mut cols = vec![0usize; n];
    for _ in 0..n {
        let mut changed = false;
        for (i, node) in graph.nodes.iter().enumerate() {
            let mut max_dep = 0usize;
            let mut has_dep = false;
            for dep in Graph::node_dependencies(node) {
                if let Some(&dep_idx) = id_to_idx.get(dep) {
                    has_dep = true;
                    max_dep = max_dep.max(cols[dep_idx] + 1);
                }
            }
            if has_dep && max_dep > cols[i] {
                cols[i] = max_dep.min(n.saturating_sub(1));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Pull zero-dependency generator nodes (e.g., overlay equations/text) immediately
    // upstream of their earliest consumer to avoid long cross-graph diagonal wires.
    let mut min_consumer = vec![None::<usize>; n];
    for node in &graph.nodes {
        let Some(&dst_idx) = id_to_idx.get(&node.id) else {
            continue;
        };
        for dep in Graph::node_dependencies(node) {
            if let Some(&src_idx) = id_to_idx.get(dep) {
                let c = cols[dst_idx];
                min_consumer[src_idx] = Some(min_consumer[src_idx].map_or(c, |prev| prev.min(c)));
            }
        }
    }
    for (i, node) in graph.nodes.iter().enumerate() {
        if Graph::node_dependencies(node).is_empty()
            && let Some(c) = min_consumer[i]
        {
            cols[i] = c.saturating_sub(1);
        }
    }

    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &col) in cols.iter().enumerate() {
        buckets.entry(col).or_default().push(i);
    }

    const START_X: f32 = 18.0;
    const COL_STEP: f32 = GRAPH_CARD_W + 26.0;
    const ROW_STEP: f32 = GRAPH_CARD_H + 12.0;
    const CANVAS_H: f32 = 198.0;

    let mut row_y = vec![0.0_f32; n];
    for (col, mut indices) in buckets {
        if col > 0 {
            indices.sort_by(|&a, &b| {
                let avg_y = |idx: usize| -> f32 {
                    let deps = Graph::node_dependencies(&graph.nodes[idx]);
                    let mut sum = 0.0_f32;
                    let mut cnt = 0usize;
                    for d in deps {
                        if let Some(&d_idx) = id_to_idx.get(d)
                            && cols[d_idx] < col
                        {
                            sum += row_y[d_idx];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        sum / cnt as f32
                    } else {
                        idx as f32 * ROW_STEP
                    }
                };
                avg_y(a).total_cmp(&avg_y(b)).then_with(|| a.cmp(&b))
            });
        }
        let total_h = (indices.len().saturating_sub(1) as f32) * ROW_STEP + GRAPH_CARD_H;
        let start_y = ((CANVAS_H - total_h) * 0.5).max(14.0);
        let x = START_X + (col as f32) * COL_STEP;
        for (row_i, &node_idx) in indices.iter().enumerate() {
            let y = start_y + (row_i as f32) * ROW_STEP;
            row_y[node_idx] = y;
            positions.insert(graph.nodes[node_idx].id.clone(), [x, y]);
        }
    }
    positions
}

fn load_and_reflect(
    scene_path: &Path,
    base_dir: &Path,
    inspect_node: Option<&NodeId>,
) -> Result<(Graph, CompiledGraph, HashMap<NodeId, ReflectedShader>)> {
    let graph = load_graph(scene_path)?;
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
    let mut paths = vec![scene_path.to_path_buf(), track_store_path(scene_path)];
    for clip in &graph.audio {
        paths.push(base_dir.join(&clip.path));
    }
    for node in &graph.nodes {
        match &node.kind {
            NodeKind::Shader { path, .. } | NodeKind::Overlay { path, .. } => {
                paths.push(base_dir.join(path));
            }
            NodeKind::Text {
                font: Some(path), ..
            } => {
                paths.push(base_dir.join(path));
            }
            _ => {}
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
