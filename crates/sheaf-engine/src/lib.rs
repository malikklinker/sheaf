//! Headless pass-based `wgpu` + `naga` render-graph engine for Sheaf.
//!
//! `sheaf-engine` has **no UI dependencies**. Its [`executor::RenderEngine`]
//! accepts a `wgpu::Device` and `wgpu::Queue` via dependency injection so
//! `sheaf-cli` can pass a headless device and `sheaf-studio` can share Rune's
//! GPU device for zero-copy viewports.

pub mod capture;
pub mod executor;
pub mod export;
pub mod gpu;
pub mod loader;
pub mod pipeline;
pub mod pool;
pub mod reflect;
pub mod text;

pub use capture::{CaptureSlot, read_rgba8, write_png};
pub use executor::{FrameResult, PassReport, RenderEngine, StatefulContext, validate_shader_wires};
pub use export::{ExportOptions, ExportReport, VideoEncoderKind, export_mp4};
pub use gpu::{AdapterReport, Backend, GpuOptions, create_headless, enumerate_adapters};
pub use loader::{load_graph, save_track_store, track_store_path};
pub use pipeline::{HDR_FORMAT, OUTPUT_FORMAT};
pub use pool::{PoolHandle, PoolStats, TexturePool, TextureSpec};
pub use reflect::{
    ReflectError, ReflectedField, ReflectedSampler, ReflectedShader, ReflectedTexture,
    ReflectedUniformBlock, pack_uniforms, reflect_wgsl,
};
pub use text::validate_text_glyphs;
