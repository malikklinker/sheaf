//! Immutable execution plans and GPU pipeline preparation.
use super::{FrameResult, RenderEngine, validate_shader_wires};
use crate::pipeline::{
    COMPOSITE_WGSL, CompiledShaderPass, HDR_FORMAT, OUTPUT_FORMAT, OVERLAY_WGSL, TONEMAP_WGSL,
};
use anyhow::{Context, Result, ensure};
use sheaf_graph::{Graph, NodeId, NodeKind, validate};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Validated schedule and shader pipelines for an immutable scene on one device.
/// Prepare again after editing WGSL. Frame inputs and history remain on the engine.
pub struct PreparedGraph<'a> {
    identity: Arc<()>,
    pub(super) graph: Cow<'a, Graph>,
    pub(super) base_dir: Cow<'a, Path>,
    pub(super) device: wgpu::Device,
    pub(super) compiled: sheaf_graph::CompiledGraph,
    pub(super) shaders: HashMap<usize, Arc<CompiledShaderPass>>,
    pub(super) composite: Arc<CompiledShaderPass>,
    pub(super) overlay: Arc<CompiledShaderPass>,
    pub(super) tonemap: Arc<CompiledShaderPass>,
    pub(super) feedback_latched_indices: HashSet<usize>,
}

impl PreparedGraph<'_> {
    /// Retain an immutable snapshot across editor redraws without borrowing the document.
    pub fn into_owned(self) -> PreparedGraph<'static> {
        PreparedGraph {
            identity: self.identity,
            graph: Cow::Owned(self.graph.into_owned()),
            base_dir: Cow::Owned(self.base_dir.into_owned()),
            device: self.device,
            compiled: self.compiled,
            shaders: self.shaders,
            tonemap: self.tonemap,
            overlay: self.overlay,
            composite: self.composite,
            feedback_latched_indices: self.feedback_latched_indices,
        }
    }
}

impl RenderEngine {
    /// Compile once for a frame range, before starting any output streams.
    pub fn prepare<'a>(
        &mut self,
        graph: &'a Graph,
        base_dir: &'a Path,
        inspect_node: Option<&NodeId>,
    ) -> Result<PreparedGraph<'a>> {
        let compiled = validate::compile(graph, inspect_node)?;
        // Pre-compile/reflect shader passes & validate wire names against Naga bindings.
        let mut shaders = HashMap::new();
        for pass in &compiled.passes {
            let node = &graph.nodes[pass.node_index];
            if let NodeKind::Shader {
                path,
                entry,
                inputs,
                ..
            } = &node.kind
            {
                let source = crate::presets::shader_source(base_dir, path)
                    .with_context(|| format!("load shader `{path}` for node `{}`", node.id))?;
                let compiled_pass = self.cache.shared(
                    &self.device,
                    node.id.as_str(),
                    &source,
                    entry.as_deref(),
                    HDR_FORMAT,
                )?;
                validate_shader_wires(node.id.as_str(), inputs, &compiled_pass.reflected)?;
                shaders.insert(pass.pass_index, compiled_pass.clone());
            }
        }

        // Ensure built-in composite, overlay, and tonemap pipelines are compiled before encoding.
        let composite = self
            .cache
            .shared(
                &self.device,
                "__sheaf_composite",
                COMPOSITE_WGSL,
                Some("fs_main"),
                HDR_FORMAT,
            )?
            .clone();
        let overlay = self
            .cache
            .shared(
                &self.device,
                "__sheaf_overlay",
                OVERLAY_WGSL,
                Some("fs_main"),
                HDR_FORMAT,
            )?
            .clone();
        let tonemap = self
            .cache
            .shared(
                &self.device,
                "__sheaf_tonemap",
                TONEMAP_WGSL,
                Some("fs_main"),
                OUTPUT_FORMAT,
            )?
            .clone();

        let feedback_latched_indices: HashSet<usize> = compiled
            .feedback_sources
            .iter()
            .map(|&(_, idx)| idx)
            .collect();

        Ok(PreparedGraph {
            identity: Arc::new(()),
            graph: Cow::Borrowed(graph),
            base_dir: Cow::Borrowed(base_dir),
            device: self.device.clone(),
            compiled,
            shaders,
            tonemap,
            overlay,
            composite,
            feedback_latched_indices,
        })
    }

    /// Reset history and simulate [0, start) for accurate partial exports.
    /// Scenes with no reachable feedback need no warm-up.
    pub fn replay_before(
        &mut self,
        prepared: &PreparedGraph<'_>,
        start: u64,
        scale: f32,
    ) -> Result<()> {
        self.reset_feedback();
        if !prepared.compiled.feedback_sources.is_empty() {
            for frame in 0..start {
                let sample = prepared.compiled.scene.fps.sample(frame);
                self.render_prepared(prepared, sample, scale)
                    .with_context(|| format!("replay frame {frame}"))?;
            }
        }
        Ok(())
    }
}

/// History belongs to one immutable snapshot and resolution. Keep a token
/// rather than a raw pointer so that a newly prepared plan can never alias it.
pub(super) struct ReplayCursor {
    identity: Arc<()>,
    scale: f32,
    frame: u64,
}

impl ReplayCursor {
    fn next(&self, identity: &Arc<()>, frame: u64, scale: f32) -> Option<u64> {
        (Arc::ptr_eq(&self.identity, identity) && self.scale == scale && self.frame < frame)
            .then(|| self.frame + 1)
    }
}

impl RenderEngine {
    /// Render an arbitrary frame with the feedback it would have after sequential playback.
    /// Forward seeks run only missing ticks. Backward or repeated seeks, new plans,
    /// scale changes and calls to render_prepared invalidate the previous cursor.
    /// This is synchronous and can cost O(frame) GPU passes per temporal source.
    pub fn render_replayed(
        &mut self,
        prepared: &PreparedGraph<'_>,
        frame: u64,
        scale: f32,
    ) -> Result<FrameResult> {
        let scene = &prepared.compiled.scene;
        ensure!(
            frame < scene.fps.frame_count(scene.duration)?,
            "replay frame {frame} is outside the scene"
        );
        ensure!(
            !self.live_fft_uploaded
                && self.stateful.live_tracks.is_empty()
                && self.stateful.switch_overrides.is_empty(),
            "clear live inputs and switch overrides before offline replay"
        );
        let resume = self
            .replay_cursor
            .take()
            .and_then(|cursor| cursor.next(&prepared.identity, frame, scale));
        if resume.is_none() {
            self.reset_feedback();
            // An earlier scene can leave a non-silent file-backed FFT on this engine.
            if prepared.graph.audio.is_empty() {
                self.clear_fft_texture();
            }
        }
        if !prepared.compiled.feedback_sources.is_empty() {
            for tick in resume.unwrap_or(0)..frame {
                self.render_prepared(prepared, scene.fps.sample(tick), scale)
                    .with_context(|| format!("replay frame {tick}"))?;
            }
        }
        let result = self.render_prepared(prepared, scene.fps.sample(frame), scale)?;
        self.replay_cursor = Some(ReplayCursor {
            identity: prepared.identity.clone(),
            scale,
            frame,
        });
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_only_matching_forward_seeks() {
        let plan = Arc::new(());
        let cursor = ReplayCursor {
            identity: plan.clone(),
            frame: 12,
            scale: 1.0,
        };
        assert_eq!(cursor.next(&plan, 13, 1.0), Some(13));
        assert_eq!(cursor.next(&plan, 50, 1.0), Some(13));
        assert_eq!(cursor.next(&plan, 12, 1.0), None);
        assert_eq!(cursor.next(&plan, 7, 1.0), None);
        assert_eq!(cursor.next(&plan, 13, 0.5), None);
        assert_eq!(cursor.next(&Arc::new(()), 13, 1.0), None);
    }
}
