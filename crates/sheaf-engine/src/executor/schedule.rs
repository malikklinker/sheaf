//! Per-frame branch selection over the fully validated static schedule.
use super::{StatefulContext, eval_with_live};
use sheaf_graph::{CompiledGraph, ExecutionMode, Graph, Node, NodeKind, ParamValue, TrackId};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Action {
    Skip,
    Run,
    Copy(usize),
}

/// Resolve the same branch for the Studio graph view and the GPU schedule.
/// None denotes the default branch, including an out-of-range override.
pub fn switch_index(
    graph: &Graph,
    node: &Node,
    time: f64,
    override_index: Option<usize>,
    live_tracks: Option<&HashMap<TrackId, f32>>,
) -> Option<usize> {
    let NodeKind::Switch {
        selector, cases, ..
    } = &node.kind
    else {
        return None;
    };
    let live = graph.scene.mode == ExecutionMode::Stateful;
    if live && override_index.is_some() {
        return override_index.filter(|&idx| idx < cases.len());
    }
    let value = match live_tracks {
        Some(tracks) if live => eval_with_live(selector, time, &graph.tracks, tracks),
        _ => selector.eval_with_tracks(time, &graph.tracks),
    };
    let index = match value {
        ParamValue::Uint(v) => v as usize,
        ParamValue::Int(v) if v >= 0 => v as usize,
        ParamValue::Bool(v) => usize::from(v),
        ParamValue::Float(v) if v >= 0.0 => v.round() as usize,
        _ => return None,
    };
    (index < cases.len()).then_some(index)
}

/// A single reverse traversal suffices because every intra-frame edge points
/// backward. Keep all feedback producers running, even behind inactive switches.
pub(super) fn select(
    graph: &Graph,
    plan: &CompiledGraph,
    time: f64,
    state: &StatefulContext,
) -> Vec<Action> {
    let mut actions = vec![Action::Skip; plan.passes.len()];
    actions[plan.target_pass] = Action::Run;
    for &(_, source) in &plan.feedback_sources {
        actions[source] = Action::Run;
    }
    for pass in plan.passes.iter().rev() {
        if actions[pass.pass_index] == Action::Skip {
            continue;
        }
        let node = &graph.nodes[pass.node_index];
        if let NodeKind::Switch { cases, default, .. } = &node.kind {
            let index = switch_index(
                graph,
                node,
                time,
                state.switch_overrides.get(&node.id).copied(),
                Some(&state.live_tracks),
            );
            let id = index.and_then(|i| cases.get(i)).unwrap_or(default);
            let chosen = *pass
                .depends_on
                .iter()
                .find(|&&idx| &plan.passes[idx].id == id)
                .expect("compiled switch must depend on each branch");
            actions[pass.pass_index] = Action::Copy(chosen);
            actions[chosen] = Action::Run;
        } else {
            for &dep in &pass.depends_on {
                actions[dep] = Action::Run;
            }
        }
    }
    actions
}

#[cfg(test)]
mod tests {
    use super::{Action::*, *};
    use sheaf_graph::{Node, NodeId, ParamExpr, SceneConfig, compile};

    #[test]
    fn overrides_prune_only_unused_branches_and_keep_feedback_alive() {
        let node = |name: &str, kind| Node {
            id: NodeId::from(name),
            kind,
            span: None,
        };
        let prev = |src: &str| NodeKind::Feedback {
            source: NodeId::from(src),
            init: None,
        };
        let mut graph = Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: Default::default(),
            audio: vec![],
            nodes: vec![
                node("a", prev("sim")),
                node("b", prev("sim")),
                node("sim", prev("sim")),
                node(
                    "out",
                    NodeKind::Switch {
                        selector: ParamExpr::Const(ParamValue::Float(1.0)),
                        cases: vec![NodeId::from("a"), NodeId::from("b")],
                        default: NodeId::from("a"),
                    },
                ),
            ],
            output: NodeId::from("out"),
        };
        let mut state = StatefulContext::default();
        state.switch_overrides.insert(graph.output.clone(), 9);
        let plan = compile(&graph, None).unwrap();
        assert_eq!(
            select(&graph, &plan, 0.0, &state),
            [Skip, Run, Copy(1), Run]
        );
        graph.scene.mode = ExecutionMode::Stateful;
        assert_eq!(
            select(&graph, &plan, 0.0, &state),
            [Run, Skip, Copy(0), Run]
        );
    }
}
