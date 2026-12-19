//! Pure CPU core for Sheaf render graphs.
//!
//! This crate intentionally has **zero** GPU (`wgpu`) or UI dependencies so that
//! graph parsing, cycle detection, lifetime analysis, parameter interpolation,
//! and rational timeline arithmetic can be tested and embedded cleanly anywhere.

pub mod curve;
pub mod dsl;
pub mod ir;
pub mod param;
pub mod signal;
pub mod time;
pub mod validate;

pub use curve::{
    CurveKey, FCurve, HandleMode, Interp, SampledTrack, Track, TrackId, TrackKind, TrackStore,
};
pub use dsl::{DslError, format_graph, parse_str};
pub use ir::{
    AudioClip, BlendMode, CompositeLayer, ExecutionMode, Graph, Node, NodeId, NodeKind,
    SceneConfig, Span, TextAlign,
};
pub use param::{Easing, Keyframe, ParamExpr, ParamType, ParamValue};
pub use time::{FrameRate, Sample, TimeError};
pub use validate::{CompiledGraph, CompiledPass, GraphError, compile};
