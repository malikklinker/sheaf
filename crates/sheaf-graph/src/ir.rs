//! Intermediate representation (IR) for pass-based Sheaf render graphs.

use crate::{
    curve::{Track, TrackId, TrackStore},
    param::{ParamExpr, ParamValue},
    time::FrameRate,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt};

/// Horizontal text or Typst overlay anchor alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

impl TextAlign {
    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "left" => Some(Self::Left),
            "center" => Some(Self::Center),
            "right" => Some(Self::Right),
            _ => None,
        }
    }
}

impl fmt::Display for TextAlign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Left => "left",
            Self::Center => "center",
            Self::Right => "right",
        };
        f.write_str(name)
    }
}

fn default_audio_gain() -> f32 {
    1.0
}

fn default_reveal_expr() -> ParamExpr {
    ParamExpr::Const(ParamValue::Float(1.0))
}

fn default_typst_ppi() -> f32 {
    288.0
}

/// Audio clip attached to the timeline for synchronized playback, FFT extraction, and MP4 muxing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioClip {
    pub id: String,
    pub path: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub offset: f64,
    #[serde(default = "default_audio_gain")]
    pub gain: f32,
}

/// Controls how conditional `Switch` nodes resolve branch selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionMode {
    /// Pure function of timeline `Sample` time (deterministic random-access scrubbing).
    #[default]
    Timeline,
    /// Opt-in live/stateful mode enabling runtime overrides & stateful switch triggers.
    Stateful,
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Timeline => "timeline",
            Self::Stateful => "stateful",
        };
        f.write_str(s)
    }
}

/// Stable identifier for a render-pass node in a [`Graph`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub String);

impl NodeId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for NodeId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

/// 1-based source location in a `.sheaf` file for precise error diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Linear-space compositing blend modes executed in `Rgba16Float`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BlendMode {
    #[default]
    Over,
    Add,
    Multiply,
    Screen,
}

impl BlendMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Over => 0,
            Self::Add => 1,
            Self::Multiply => 2,
            Self::Screen => 3,
        }
    }

    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "over" => Some(Self::Over),
            "add" => Some(Self::Add),
            "multiply" => Some(Self::Multiply),
            "screen" => Some(Self::Screen),
            _ => None,
        }
    }
}

impl fmt::Display for BlendMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Over => "over",
            Self::Add => "add",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
        };
        f.write_str(name)
    }
}

/// One layer stacked onto the base texture inside a [`NodeKind::Composite`] node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeLayer {
    pub source: NodeId,
    pub blend: BlendMode,
    pub opacity: ParamExpr,
}

/// Coarse GPU pass operation represented by a node in the render graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NodeKind {
    Shader {
        path: String,
        entry: Option<String>,
        inputs: BTreeMap<String, NodeId>,
        params: BTreeMap<String, ParamExpr>,
    },
    Composite {
        base: NodeId,
        layers: Vec<CompositeLayer>,
    },
    Text {
        content: String,
        size: ParamExpr,
        pos: ParamExpr,
        color: ParamExpr,
        opacity: ParamExpr,
        #[serde(default)]
        align: TextAlign,
        #[serde(default = "default_reveal_expr")]
        reveal: ParamExpr,
        #[serde(default)]
        font: Option<String>,
    },
    Typst {
        source: String,
        #[serde(default = "default_typst_ppi")]
        ppi: f32,
        pos: ParamExpr,
        scale: ParamExpr,
        opacity: ParamExpr,
        #[serde(default)]
        align: TextAlign,
        #[serde(default = "default_reveal_expr")]
        reveal: ParamExpr,
    },
    Overlay {
        path: String,
        pos: ParamExpr,
        scale: ParamExpr,
        opacity: ParamExpr,
    },
    Feedback {
        source: NodeId,
        init: Option<NodeId>,
    },
    Switch {
        selector: ParamExpr,
        cases: Vec<NodeId>,
        default: NodeId,
    },
}

/// A named render-pass node inside a [`Graph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub kind: NodeKind,
    pub span: Option<Span>,
}

/// Output dimensions, rational frame rate, execution mode, and timeline duration of a scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneConfig {
    pub width: u32,
    pub height: u32,
    pub fps: FrameRate,
    pub duration: f64,
    #[serde(default)]
    pub mode: ExecutionMode,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: FrameRate::default(),
            duration: 6.0,
            mode: ExecutionMode::default(),
        }
    }
}

/// Complete declarative render-graph document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signals: Option<crate::signal::Signals>,
    pub scene: SceneConfig,
    #[serde(default)]
    pub tracks: BTreeMap<TrackId, Track>,
    #[serde(default)]
    pub audio: Vec<AudioClip>,
    pub nodes: Vec<Node>,
    pub output: NodeId,
}

impl Graph {
    /// Merges GUI-edited or sidecar `.tracks.json` tracks into `self.tracks`.
    pub fn apply_track_store(&mut self, store: &TrackStore) {
        for (id, track) in &store.tracks {
            self.tracks.insert(id.clone(), track.clone());
        }
    }

    /// Extracts all current [`Track`]s into a [`TrackStore`] for sidecar serialization.
    pub fn track_store(&self) -> TrackStore {
        TrackStore {
            tracks: self
                .tracks
                .iter()
                .filter(|(id, _)| {
                    !self
                        .signals
                        .as_ref()
                        .is_some_and(|p| p.outputs.contains_key(*id))
                })
                .map(|(id, t)| (id.clone(), t.clone()))
                .collect(),
        }
    }

    /// Looks up a node by its stable [`NodeId`].
    pub fn node(&self, id: &NodeId) -> Option<&Node> {
        self.nodes.iter().find(|n| &n.id == id)
    }

    /// Returns intra-frame upstream [`NodeId`] dependencies referenced by `node`,
    /// in deterministic order. Excludes [`NodeKind::Feedback::source`] because it is
    /// a cross-frame back-edge (reads frame `t - 1`).
    pub fn node_dependencies(node: &Node) -> Vec<&NodeId> {
        match &node.kind {
            NodeKind::Shader { inputs, .. } => inputs.values().collect(),
            NodeKind::Composite { base, layers } => {
                let mut deps = Vec::with_capacity(1 + layers.len());
                deps.push(base);
                for layer in layers {
                    deps.push(&layer.source);
                }
                deps
            }
            NodeKind::Text { .. } | NodeKind::Typst { .. } | NodeKind::Overlay { .. } => Vec::new(),
            NodeKind::Feedback { init, .. } => init.iter().collect(),
            NodeKind::Switch { cases, default, .. } => {
                let mut deps = Vec::with_capacity(cases.len() + 1);
                for c in cases {
                    if !deps.contains(&c) {
                        deps.push(c);
                    }
                }
                if !deps.contains(&default) {
                    deps.push(default);
                }
                deps
            }
        }
    }

    /// Returns all [`NodeId`]s referenced by `node`, including cross-frame
    /// [`NodeKind::Feedback::source`] references, for existence validation.
    pub fn all_referenced_nodes(node: &Node) -> Vec<&NodeId> {
        let mut refs = Self::node_dependencies(node);
        if let NodeKind::Feedback { source, .. } = &node.kind {
            refs.push(source);
        }
        refs
    }
}
