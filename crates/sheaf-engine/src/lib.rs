//! Headless pass-based `wgpu` + `naga` render-graph engine for Sheaf.
//!
//! `sheaf-engine` has **no UI dependencies**. Its [`executor::RenderEngine`]
//! accepts a `wgpu::Device` and `wgpu::Queue` via dependency injection so
//! `sheaf-cli` can pass a headless device and `sheaf-studio` can share Rune's
//! GPU device for zero-copy viewports.

pub mod assets;
pub mod audio;
pub mod capture;
pub mod executor;
pub mod export;
pub mod gpu;
pub mod loader;
pub mod pipeline;
pub mod pool;
pub mod presets;
pub mod reflect;
pub mod text;

pub use audio::{
    DecodedAudio, FFT_TEX_HEIGHT, FFT_TEX_WIDTH, LiveAudioAnalyzer, decode_audio_file,
    extract_band_track, extract_onset_track, extract_rms_track, f32_to_f16, mix_audio_clips,
    waveform_peaks, write_wav_f32_stereo,
};
pub use capture::{CaptureSlot, read_rgba8, write_png};
pub use executor::{
    FrameResult, PassReport, PreparedGraph, RenderEngine, StatefulContext, validate_shader_wires,
};
pub use export::{ExportOptions, ExportReport, VideoEncoderKind, export_mp4};
pub use gpu::{AdapterReport, Backend, GpuOptions, create_headless, enumerate_adapters};
pub use loader::{load_graph, save_track_store, track_store_path};
pub use pipeline::{HDR_FORMAT, OUTPUT_FORMAT};
pub use pool::{PoolHandle, PoolStats, TexturePool, TextureSpec};
pub use reflect::{
    ReflectError, ReflectedField, ReflectedSampler, ReflectedShader, ReflectedTexture,
    ReflectedUniformBlock, pack_uniforms, reflect_wgsl,
};
pub use text::{
    interpolate_text_template, rasterize_text_kinetic, render_typst_rgba, validate_text_glyphs,
    validate_text_glyphs_with_font,
};
