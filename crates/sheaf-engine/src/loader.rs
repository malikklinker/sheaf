//! Unified scene loader supporting `.sheaf`, IR `.json`, `.py` meta-scripts,
//! and sidecar `.tracks.json` curve overrides.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sheaf_graph::signal::{Op, Signals};
use sheaf_graph::{ExecutionMode, Graph, NodeId, NodeKind, TrackStore, dsl};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Sidecar track store path (`<scene>.tracks.json`, e.g. `wave.sheaf.tracks.json`).
pub fn track_store_path(scene_path: &Path) -> PathBuf {
    let mut os = scene_path.as_os_str().to_os_string();
    os.push(".tracks.json");
    PathBuf::from(os)
}

/// Loads a [`Graph`] from `.sheaf`, IR `.json`, or `.py` and overlays any `.tracks.json` sidecar.
pub fn load_graph(scene_path: &Path) -> Result<Graph> {
    Ok(load_document(scene_path)?.0)
}

/// Source values before Studio overrides. Keep these across saves to detect reversions.
pub struct SourceValues {
    signals: Option<Signals>,
    nodes: BTreeMap<NodeId, NodeKind>,
    mode: ExecutionMode,
}

#[derive(Serialize, Deserialize)]
struct Sidecar {
    #[serde(flatten)]
    tracks: TrackStore,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signal_override: Option<SignalEdit>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    node_overrides: BTreeMap<NodeId, NodeEdit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mode_override: Option<ExecutionMode>,
}

#[derive(Serialize, Deserialize)]
struct NodeEdit {
    original: NodeKind,
    edited: NodeKind,
}

/// Keep the instruction layout as an optimistic concurrency check. Source line
/// movement and input recordings do not change the meaning of instruction IDs.
fn signal_layout(graph: &Graph) -> Option<Signals> {
    let p = graph.signals.as_ref()?;
    let ops = p
        .ops
        .iter()
        .map(|op| match op {
            Op::Input(id, _) => Op::Input(id.clone(), Vec::new()),
            other => other.clone(),
        })
        .collect();
    Some(Signals {
        ops,
        hz: p.hz,
        outputs: p.outputs.clone(),
        source_lines: vec![],
    })
}

#[derive(Serialize, Deserialize)]
struct SignalEdit {
    original: Signals,
    changes: BTreeMap<usize, Op>,
}

impl SignalEdit {
    fn between(source: &SourceValues, graph: &Graph) -> Result<Option<Self>> {
        let edited = signal_layout(graph);
        if edited == source.signals {
            return Ok(None);
        }
        let original = source.signals.as_ref().context("missing source program")?;
        let edited = edited.context("missing edited program")?;
        anyhow::ensure!(
            edited.hz == original.hz
                && edited.outputs == original.outputs
                && edited.ops.len() == original.ops.len(),
            "changed signal layout"
        );
        let changes = edited
            .ops
            .into_iter()
            .enumerate()
            .filter(|(i, op)| original.ops[*i] != *op)
            .collect();
        Ok(Some(Self {
            original: original.clone(),
            changes,
        }))
    }

    fn apply(self, graph: &mut Graph) -> Result<()> {
        let current = signal_layout(graph).context("missing signal program")?;
        let mut expected = self.original;
        for (&index, op) in &self.changes {
            let slot = expected
                .ops
                .get_mut(index)
                .context("invalid signal override index")?;
            anyhow::ensure!(
                !matches!(slot, Op::Input(..)) && !matches!(op, Op::Input(..)),
                "cannot replace a recorded input"
            );
            if current.ops.get(index) == Some(op) {
                *slot = op.clone();
            }
        }
        anyhow::ensure!(
            current == expected,
            "signal program changed in source. Reconcile signal_override before loading"
        );
        let p = graph.signals.as_mut().unwrap();
        for (index, op) in self.changes {
            p.ops[index] = op;
        }
        Ok(())
    }
}

pub fn load_document(scene_path: &Path) -> Result<(Graph, SourceValues)> {
    let ext = scene_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    let mut graph = match ext.as_deref() {
        Some("py") => load_python_scene(scene_path)?,
        Some("json") => {
            let raw = std::fs::read_to_string(scene_path)
                .with_context(|| format!("read JSON IR {}", scene_path.display()))?;
            parse_ir(raw.as_bytes())
                .with_context(|| format!("parse JSON IR {}", scene_path.display()))?
        }
        _ => {
            let src = std::fs::read_to_string(scene_path)
                .with_context(|| format!("read scene {}", scene_path.display()))?;
            dsl::parse_str(&src).context("parse .sheaf DSL")?
        }
    };

    let source = SourceValues {
        signals: signal_layout(&graph),
        nodes: graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.kind.clone()))
            .collect(),
        mode: graph.scene.mode,
    };
    let tracks_path = track_store_path(scene_path);
    if tracks_path.is_file() {
        let raw = std::fs::read_to_string(&tracks_path)
            .with_context(|| format!("read tracks sidecar {}", tracks_path.display()))?;
        let store: Sidecar = serde_json::from_str(&raw)
            .with_context(|| format!("parse tracks sidecar {}", tracks_path.display()))?;
        graph.apply_track_store(&store.tracks);
        if let Some(edit) = store.signal_override {
            edit.apply(&mut graph).with_context(|| {
                format!("signal override conflict in {}", tracks_path.display())
            })?;
        }
        if let Some(mode) = store.mode_override {
            graph.scene.mode = mode;
        }
        for (id, edit) in store.node_overrides {
            let node = graph
                .nodes
                .iter_mut()
                .find(|n| n.id == id)
                .with_context(|| {
                    format!("missing overridden node {id} in {}", scene_path.display())
                })?;
            anyhow::ensure!(
                node.kind == edit.original || node.kind == edit.edited,
                "node {id} changed in source and {}. Reconcile its node_overrides entry.",
                tracks_path.display()
            );
            node.kind = edit.edited;
        }
    }

    graph.bake_signals().map_err(anyhow::Error::msg)?;
    Ok((graph, source))
}

/// Save tracks and changed generated nodes together. The source script stays untouched.
pub fn save_edits(scene_path: &Path, graph: &Graph, source: &SourceValues) -> Result<()> {
    let mut store = Sidecar {
        tracks: graph.track_store(),
        signal_override: None,
        node_overrides: BTreeMap::new(),
        mode_override: None,
    };
    if scene_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("py") || e.eq_ignore_ascii_case("json"))
    {
        store.signal_override = SignalEdit::between(source, graph)?;
        store.mode_override = (source.mode != graph.scene.mode).then_some(graph.scene.mode);
        for node in &graph.nodes {
            let original = source.nodes.get(&node.id).context("missing source node")?;
            if original != &node.kind {
                store.node_overrides.insert(
                    node.id.clone(),
                    NodeEdit {
                        original: original.clone(),
                        edited: node.kind.clone(),
                    },
                );
            }
        }
    }
    write_sidecar(scene_path, &store)
}

pub fn save_track_store(scene_path: &Path, graph: &Graph) -> Result<()> {
    let path = track_store_path(scene_path);
    let mut store = if path.is_file() {
        serde_json::from_slice::<Sidecar>(&std::fs::read(&path)?)?
    } else {
        Sidecar {
            tracks: TrackStore::default(),
            signal_override: None,
            node_overrides: BTreeMap::new(),
            mode_override: None,
        }
    };
    store.tracks = graph.track_store();
    write_sidecar(scene_path, &store)
}

fn write_sidecar(scene_path: &Path, store: &Sidecar) -> Result<()> {
    let path = track_store_path(scene_path);
    let bytes = serde_json::to_vec_pretty(store)?;
    replace_file(&path, &bytes).with_context(|| format!("write {}", path.display()))
}

/// Publish a complete DSL file or sidecar via a same-directory rename.
pub fn replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let target = if path.is_symlink() {
        path.canonicalize()?
    } else {
        path.to_owned()
    };
    let mut name = target.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let pending = PathBuf::from(name);
    let mut file = std::fs::File::create_new(&pending)?;
    let result = (|| -> Result<()> {
        if let Ok(meta) = target.metadata() {
            anyhow::ensure!(
                !meta.permissions().readonly(),
                "{} is read-only",
                path.display()
            );
            file.set_permissions(meta.permissions())?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&pending, &target)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(pending);
    }
    result
}

fn parse_ir(bytes: &[u8]) -> Result<Graph> {
    #[derive(Deserialize)]
    struct Document {
        #[serde(default = "legacy_version")]
        schema_version: u32,
        #[serde(flatten)]
        graph: Graph,
    }
    fn legacy_version() -> u32 {
        1
    }
    let doc: Document = serde_json::from_slice(bytes)?;
    anyhow::ensure!(
        doc.schema_version == 1,
        "unsupported Sheaf IR version {}",
        doc.schema_version
    );
    Ok(doc.graph)
}

fn load_python_scene(script_path: &Path) -> Result<Graph> {
    let python_bin = std::env::var("SHEAF_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut cmd = Command::new(&python_bin);
    cmd.arg(script_path).arg("--emit-ir").arg("-");

    let mut python_paths: Vec<PathBuf> = Vec::new();
    if let Some(sdk_dir) = find_python_sdk_dir(script_path) {
        python_paths.push(sdk_dir);
    }
    if let Ok(existing) = std::env::var("PYTHONPATH")
        && !existing.is_empty()
    {
        python_paths.extend(std::env::split_paths(&existing));
    }
    if !python_paths.is_empty() {
        let joined = std::env::join_paths(python_paths).context("build PYTHONPATH")?;
        cmd.env("PYTHONPATH", joined);
    }

    let output = cmd
        .output()
        .with_context(|| format!("launch `{python_bin}` for {}", script_path.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "python scene script `{}` failed ({}):\n{}",
            script_path.display(),
            output.status,
            stderr.trim()
        );
    }

    let json = String::from_utf8(output.stdout).context("python IR output is not valid UTF-8")?;
    parse_ir(json.as_bytes())
        .with_context(|| format!("parse emitted JSON IR from {}", script_path.display()))
}

fn find_python_sdk_dir(script_path: &Path) -> Option<PathBuf> {
    let abs = std::fs::canonicalize(script_path).unwrap_or_else(|_| script_path.to_path_buf());
    for anc in abs.ancestors() {
        let candidate = anc.join("python");
        if candidate.join("sheaf.py").is_file() {
            return Some(candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join("python");
        if candidate.join("sheaf.py").is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use sheaf_graph::{Node, SceneConfig};

    fn fixture(source: &str) -> Graph {
        Graph {
            signals: None,
            scene: SceneConfig::default(),
            tracks: Default::default(),
            audio: vec![],
            output: NodeId::from("prev"),
            nodes: vec![Node {
                id: NodeId::from("prev"),
                kind: NodeKind::Feedback {
                    source: NodeId::from(source),
                    init: None,
                },
                span: None,
            }],
        }
    }

    #[test]
    fn legacy_and_versioned_ir() {
        let graph = fixture("prev");
        let mut json = serde_json::to_value(&graph).unwrap();
        let parse = |value: &serde_json::Value| parse_ir(&serde_json::to_vec(value).unwrap());
        assert_eq!(parse(&json).unwrap(), graph);
        json["schema_version"] = 1.into();
        assert_eq!(parse(&json).unwrap(), graph);
        json["schema_version"] = 2.into();
        assert!(parse(&json).is_err());
    }

    #[test]
    fn generated_edits_survive_reload_and_detect_source_conflicts() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "sheaf-edits-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&root)?;
        let scene = root.join("scene.json");
        let original = fixture("prev");
        std::fs::write(&scene, serde_json::to_vec(&original)?)?;
        std::fs::write(track_store_path(&scene), r#"{"tracks":{}}"#)?;
        let (mut edited, source) = load_document(&scene)?;
        edited.scene.mode = ExecutionMode::Stateful;
        edited.nodes[0].kind = NodeKind::Feedback {
            source: NodeId::from("prev"),
            init: Some(NodeId::from("start")),
        };
        save_edits(&scene, &edited, &source)?;
        save_track_store(&scene, &edited)?;
        assert_eq!(load_graph(&scene)?, edited);
        assert_eq!(parse_ir(&std::fs::read(&scene)?)?, original);
        std::fs::write(&scene, serde_json::to_vec(&fixture("new"))?)?;
        assert!(
            load_graph(&scene)
                .unwrap_err()
                .to_string()
                .contains("changed in source")
        );
        std::fs::write(&scene, serde_json::to_vec(&original)?)?;
        save_edits(&scene, &original, &source)?;
        assert_eq!(load_graph(&scene)?, original);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn python_sdk_emits_compilable_v1_ir() -> Result<()> {
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/procedural_switch/scene.py");
        let graph = load_python_scene(&script)?;
        sheaf_graph::compile(&graph, None)?;
        Ok(())
    }
}
