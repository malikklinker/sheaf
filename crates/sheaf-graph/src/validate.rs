//! Graph validation, topological scheduling, dead-node pruning, and texture lifetime analysis.

use crate::curve::TrackId;
use crate::ir::{Graph, NodeId, NodeKind, SceneConfig};
use crate::param::ParamExpr;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use thiserror::Error;

/// Structural or semantic error in a [`Graph`] before GPU execution.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GraphError {
    #[error("invalid scene configuration: {0}")]
    InvalidScene(String),
    #[error("duplicate node id `{0}`")]
    DuplicateNode(NodeId),
    #[error("node `{node}` references unknown upstream node `{dependency}`")]
    UnknownNode { node: NodeId, dependency: NodeId },
    #[error("node `{node}` references unknown animation track `{track}`")]
    UnknownTrack { node: NodeId, track: TrackId },
    #[error("unknown target node `{0}`")]
    UnknownTarget(NodeId),
    #[error("cycle detected in render graph: {}", format_cycle(.0))]
    Cycle(Vec<NodeId>),
}

/// One scheduled pass inside a [`CompiledGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CompiledPass {
    /// Topological execution slot (`0..passes.len()`).
    pub pass_index: usize,
    /// Index of this node inside [`Graph::nodes`].
    pub node_index: usize,
    pub id: NodeId,
    /// Indices into [`CompiledGraph::passes`] that this pass consumes.
    pub depends_on: Vec<usize>,
    /// Last `pass_index` that reads this pass's output texture.
    ///
    /// Once `last_use_pass` finishes recording on the GPU command encoder,
    /// this pass's transient `Rgba16Float` texture can be returned to the pool
    /// and reused by later passes.
    pub last_use_pass: usize,
}

/// Validated, topologically sorted pass schedule with pruned dead nodes and computed lifetimes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CompiledGraph {
    pub scene: SceneConfig,
    pub target: NodeId,
    /// Pass to present, even when feedback producers run later.
    pub target_pass: usize,
    pub passes: Vec<CompiledPass>,
    /// Pairs `(feedback_node_id, source_pass_index)` whose `source` output must be latched
    /// at the end of the frame to feed `feedback_node_id` on the next frame.
    pub feedback_sources: Vec<(NodeId, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Color {
    White,
    Gray,
    Black,
}

/// Validates `graph` and builds an execution schedule rooted at `target` (or `graph.output`).
pub fn compile(graph: &Graph, target: Option<&NodeId>) -> Result<CompiledGraph, GraphError> {
    validate_scene(&graph.scene)?;

    let mut index_by_id = HashMap::with_capacity(graph.nodes.len());
    for (idx, node) in graph.nodes.iter().enumerate() {
        if index_by_id.insert(node.id.clone(), idx).is_some() {
            return Err(GraphError::DuplicateNode(node.id.clone()));
        }
    }

    // Validate every wire and track reference across the whole graph
    // so broken branches are caught early.
    for node in &graph.nodes {
        for dep in Graph::all_referenced_nodes(node) {
            if !index_by_id.contains_key(dep) {
                return Err(GraphError::UnknownNode {
                    node: node.id.clone(),
                    dependency: dep.clone(),
                });
            }
        }
        for expr in node_param_exprs(&node.kind) {
            if let Some(track_id) = expr.track_id()
                && !graph.tracks.contains_key(track_id)
            {
                return Err(GraphError::UnknownTrack {
                    node: node.id.clone(),
                    track: track_id.clone(),
                });
            }
        }
    }

    let target_id = target.unwrap_or(&graph.output).clone();
    let &target_idx = index_by_id
        .get(&target_id)
        .ok_or_else(|| GraphError::UnknownTarget(target_id.clone()))?;

    // Check cycles across all nodes first so cycles in uninspected branches don't hide.
    let mut colors = vec![Color::White; graph.nodes.len()];
    let mut stack = Vec::new();
    for idx in 0..graph.nodes.len() {
        if colors[idx] == Color::White {
            detect_cycle(graph, &index_by_id, idx, &mut colors, &mut stack)?;
        }
    }

    // Emit only passes reachable from `target_idx` in post-order (dependencies before consumers).
    let mut visited = HashSet::new();
    let mut ordered_node_indices = Vec::new();
    collect_post_order(
        graph,
        &index_by_id,
        target_idx,
        &mut visited,
        &mut ordered_node_indices,
    );

    // Follow temporal edges as additional roots, never as same-frame dependencies.
    // A producer may itself read another feedback node, so visit appended passes too.
    let target_pass = ordered_node_indices.len() - 1;
    let mut cursor = 0;
    while cursor < ordered_node_indices.len() {
        let node = &graph.nodes[ordered_node_indices[cursor]];
        if let NodeKind::Feedback { source, .. } = &node.kind {
            collect_post_order(
                graph,
                &index_by_id,
                index_by_id[source],
                &mut visited,
                &mut ordered_node_indices,
            );
        }
        cursor += 1;
    }

    let mut pass_by_node_idx = HashMap::with_capacity(ordered_node_indices.len());
    for (pass_idx, &node_idx) in ordered_node_indices.iter().enumerate() {
        pass_by_node_idx.insert(node_idx, pass_idx);
    }

    let mut passes = Vec::with_capacity(ordered_node_indices.len());
    for (pass_index, &node_index) in ordered_node_indices.iter().enumerate() {
        let node = &graph.nodes[node_index];
        let mut depends_on = Vec::new();
        for dep_id in Graph::node_dependencies(node) {
            let dep_node_idx = index_by_id[dep_id];
            let dep_pass_idx = pass_by_node_idx[&dep_node_idx];
            if !depends_on.contains(&dep_pass_idx) {
                depends_on.push(dep_pass_idx);
            }
        }
        passes.push(CompiledPass {
            pass_index,
            node_index,
            id: node.id.clone(),
            depends_on,
            last_use_pass: pass_index,
        });
    }

    // Compute lifetime intervals: a dependency must stay alive until the last downstream pass
    // that reads it, and the final target pass stays alive through the end of the schedule.
    for p_idx in 0..passes.len() {
        let deps = passes[p_idx].depends_on.clone();
        for dep in deps {
            passes[dep].last_use_pass = passes[dep].last_use_pass.max(p_idx);
        }
    }
    let end_pass = passes.len().saturating_sub(1);
    passes[target_pass].last_use_pass = end_pass;

    // Every reachable feedback source must remain live for the end-of-frame copy.
    let mut feedback_sources = Vec::new();
    for pass in &passes {
        let node = &graph.nodes[pass.node_index];
        if let NodeKind::Feedback { source, .. } = &node.kind {
            feedback_sources.push((node.id.clone(), pass_by_node_idx[&index_by_id[source]]));
        }
    }
    for &(_, src_pass_idx) in &feedback_sources {
        passes[src_pass_idx].last_use_pass = end_pass;
    }

    Ok(CompiledGraph {
        scene: graph.scene.clone(),
        target: target_id,
        target_pass,
        passes,
        feedback_sources,
    })
}

fn validate_scene(scene: &SceneConfig) -> Result<(), GraphError> {
    if scene.width == 0 || scene.height == 0 {
        return Err(GraphError::InvalidScene(
            "width and height must both be positive".to_string(),
        ));
    }
    if !scene.duration.is_finite() || scene.duration <= 0.0 {
        return Err(GraphError::InvalidScene(
            "duration must be finite and positive".to_string(),
        ));
    }
    Ok(())
}

fn detect_cycle(
    graph: &Graph,
    index_by_id: &HashMap<NodeId, usize>,
    node_idx: usize,
    colors: &mut [Color],
    stack: &mut Vec<usize>,
) -> Result<(), GraphError> {
    colors[node_idx] = Color::Gray;
    stack.push(node_idx);

    for dep_id in Graph::node_dependencies(&graph.nodes[node_idx]) {
        let dep_idx = index_by_id[dep_id];
        match colors[dep_idx] {
            Color::Gray => {
                let start = stack.iter().position(|&idx| idx == dep_idx).unwrap_or(0);
                let mut chain: Vec<NodeId> = stack[start..]
                    .iter()
                    .map(|&idx| graph.nodes[idx].id.clone())
                    .collect();
                chain.push(graph.nodes[dep_idx].id.clone());
                return Err(GraphError::Cycle(chain));
            }
            Color::White => {
                detect_cycle(graph, index_by_id, dep_idx, colors, stack)?;
            }
            Color::Black => {}
        }
    }

    stack.pop();
    colors[node_idx] = Color::Black;
    Ok(())
}

fn collect_post_order(
    graph: &Graph,
    index_by_id: &HashMap<NodeId, usize>,
    node_idx: usize,
    visited: &mut HashSet<usize>,
    out: &mut Vec<usize>,
) {
    if !visited.insert(node_idx) {
        return;
    }
    for dep_id in Graph::node_dependencies(&graph.nodes[node_idx]) {
        let dep_idx = index_by_id[dep_id];
        collect_post_order(graph, index_by_id, dep_idx, visited, out);
    }
    out.push(node_idx);
}

fn node_param_exprs(kind: &NodeKind) -> Vec<&ParamExpr> {
    match kind {
        NodeKind::Shader { params, .. } => params.values().collect(),
        NodeKind::Composite { layers, .. } => layers.iter().map(|l| &l.opacity).collect(),
        NodeKind::Text {
            size,
            pos,
            color,
            opacity,
            reveal,
            ..
        } => vec![size, pos, color, opacity, reveal],
        NodeKind::Typst {
            pos,
            scale,
            opacity,
            reveal,
            ..
        } => vec![pos, scale, opacity, reveal],
        NodeKind::Overlay {
            pos,
            scale,
            opacity,
            ..
        } => vec![pos, scale, opacity],
        NodeKind::Feedback { .. } => Vec::new(),
        NodeKind::Switch { selector, .. } => vec![selector],
    }
}

fn format_cycle(chain: &[NodeId]) -> String {
    chain
        .iter()
        .map(NodeId::as_str)
        .collect::<Vec<_>>()
        .join(" -> ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BlendMode, CompositeLayer, Node, NodeKind};
    use crate::param::{ParamExpr, ParamValue};
    use std::collections::BTreeMap;

    fn shader_node(id: &str, inputs: &[(&str, &str)]) -> Node {
        Node {
            id: NodeId::from(id),
            kind: NodeKind::Shader {
                path: format!("{id}.wgsl"),
                entry: None,
                inputs: inputs
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), NodeId::from(*v)))
                    .collect(),
                params: BTreeMap::new(),
            },
            span: None,
        }
    }

    #[test]
    fn diamond_lifetimes_and_dead_node_pruning() {
        let graph = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: Vec::new(),
            nodes: vec![
                shader_node("unused", &[]),
                shader_node("field", &[]),
                shader_node("glow", &[("src", "field")]),
                Node {
                    id: NodeId::from("out"),
                    kind: NodeKind::Composite {
                        base: NodeId::from("field"),
                        layers: vec![CompositeLayer {
                            source: NodeId::from("glow"),
                            blend: BlendMode::Add,
                            opacity: ParamExpr::Const(ParamValue::Float(1.0)),
                        }],
                    },
                    span: None,
                },
            ],
            output: NodeId::from("out"),
        };

        let full = compile(&graph, None).unwrap();
        let ids: Vec<_> = full.passes.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["field", "glow", "out"]);
        // `field` is read by `glow` (pass 1) AND `out` (pass 2) -> stays alive until pass 2.
        assert_eq!(full.passes[0].last_use_pass, 2);
        // `glow` is read by `out` (pass 2).
        assert_eq!(full.passes[1].last_use_pass, 2);
        assert_eq!(full.passes[2].last_use_pass, 2);

        // Inspecting `field` directly prunes `glow` and `out`.
        let inspected = compile(&graph, Some(&NodeId::from("field"))).unwrap();
        let ids: Vec<_> = inspected.passes.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["field"]);
    }

    #[test]
    fn detects_cycles_and_reports_chain() {
        let graph = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: Vec::new(),
            nodes: vec![
                shader_node("a", &[("src", "b")]),
                shader_node("b", &[("src", "a")]),
            ],
            output: NodeId::from("b"),
        };

        let err = compile(&graph, None).unwrap_err();
        assert!(matches!(err, GraphError::Cycle(_)));
    }

    #[test]
    fn temporal_roots_are_transitive_and_do_not_replace_the_target() {
        let feedback = |name: &str, source: &str| Node {
            id: NodeId::from(name),
            kind: NodeKind::Feedback {
                source: NodeId::from(source),
                init: None,
            },
            span: None,
        };
        let graph = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: vec![],
            nodes: vec![
                feedback("prev", "older"),
                feedback("older", "state"),
                shader_node("state", &[("prev", "prev")]),
                shader_node("dead", &[]),
            ],
            output: NodeId::from("prev"),
        };
        let plan = compile(&graph, None).unwrap();
        assert_eq!(plan.passes.len(), 3);
        assert_eq!(plan.passes[plan.target_pass].id, graph.output);
        assert_eq!(plan.passes[2].depends_on, vec![plan.target_pass]);
        assert!(plan.passes.iter().all(|pass| pass.last_use_pass == 2));
        assert_eq!(
            plan.feedback_sources,
            vec![(NodeId::from("prev"), 1), (NodeId::from("older"), 2)]
        );
    }

    #[test]
    fn cross_frame_feedback_loop_is_legal_and_latches_source() {
        let graph = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: Vec::new(),
            nodes: vec![
                Node {
                    id: NodeId::from("prev"),
                    kind: NodeKind::Feedback {
                        source: NodeId::from("state"),
                        init: None,
                    },
                    span: None,
                },
                shader_node("state", &[("prev", "prev")]),
                Node {
                    id: NodeId::from("out"),
                    kind: NodeKind::Composite {
                        base: NodeId::from("state"),
                        layers: Vec::new(),
                    },
                    span: None,
                },
            ],
            output: NodeId::from("out"),
        };

        let compiled = compile(&graph, None).unwrap();
        let ids: Vec<_> = compiled.passes.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["prev", "state", "out"]);
        assert_eq!(compiled.feedback_sources, vec![(NodeId::from("prev"), 1)]);
        // `state` (pass 1) must stay alive through pass 2 (`end_pass`) so it can be latched.
        assert_eq!(compiled.passes[1].last_use_pass, 2);
    }

    #[test]
    fn switch_schedules_branches_and_validates_unknown_tracks() {
        let missing_track = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: Vec::new(),
            nodes: vec![
                shader_node("a", &[]),
                shader_node("b", &[]),
                Node {
                    id: NodeId::from("sw"),
                    kind: NodeKind::Switch {
                        selector: ParamExpr::Track(TrackId::from("missing")),
                        cases: vec![NodeId::from("a"), NodeId::from("b")],
                        default: NodeId::from("a"),
                    },
                    span: None,
                },
            ],
            output: NodeId::from("sw"),
        };
        let err = compile(&missing_track, None).unwrap_err();
        assert!(matches!(err, GraphError::UnknownTrack { .. }));

        let valid = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: BTreeMap::new(),
            audio: Vec::new(),
            nodes: vec![
                shader_node("a", &[]),
                shader_node("b", &[]),
                Node {
                    id: NodeId::from("sw"),
                    kind: NodeKind::Switch {
                        selector: ParamExpr::Const(ParamValue::Float(1.0)),
                        cases: vec![NodeId::from("a"), NodeId::from("b")],
                        default: NodeId::from("a"),
                    },
                    span: None,
                },
            ],
            output: NodeId::from("sw"),
        };
        let compiled = compile(&valid, None).unwrap();
        let ids: Vec<_> = compiled.passes.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "sw"]);
    }
}
