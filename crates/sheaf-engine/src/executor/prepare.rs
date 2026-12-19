//! Immutable execution plans and GPU pipeline preparation.
use super::{RenderEngine, validate_shader_wires};
use crate::pipeline::{
    COMPOSITE_WGSL, CompiledShaderPass, HDR_FORMAT, OUTPUT_FORMAT, OVERLAY_WGSL, TONEMAP_WGSL,
};
use anyhow::{Context, Result};
use sheaf_graph::{Graph, NodeId, NodeKind, validate};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Validated schedule and shader pipelines for an immutable scene on one device.
/// Prepare again after editing WGSL. Frame inputs and history remain on the engine.
pub struct PreparedGraph<'a> {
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
                let full_path = base_dir.join(path);
                let source = std::fs::read_to_string(&full_path).with_context(|| {
                    format!(
                        "read WGSL shader `{}` for node `{}`",
                        full_path.display(),
                        node.id
                    )
                })?;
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
