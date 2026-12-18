//! Unified scene loader supporting `.sheaf`, IR `.json`, `.py` meta-scripts,
//! and sidecar `.tracks.json` curve overrides.

use anyhow::{Context, Result, bail};
use sheaf_graph::{Graph, TrackStore, dsl};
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
    let ext = scene_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    let mut graph = match ext.as_deref() {
        Some("py") => load_python_scene(scene_path)?,
        Some("json") => {
            let raw = std::fs::read_to_string(scene_path)
                .with_context(|| format!("read JSON IR {}", scene_path.display()))?;
            serde_json::from_str::<Graph>(&raw)
                .with_context(|| format!("parse JSON IR {}", scene_path.display()))?
        }
        _ => {
            let src = std::fs::read_to_string(scene_path)
                .with_context(|| format!("read scene {}", scene_path.display()))?;
            dsl::parse_str(&src).context("parse .sheaf DSL")?
        }
    };

    let tracks_path = track_store_path(scene_path);
    if tracks_path.is_file() {
        let raw = std::fs::read_to_string(&tracks_path)
            .with_context(|| format!("read tracks sidecar {}", tracks_path.display()))?;
        let store: TrackStore = serde_json::from_str(&raw)
            .with_context(|| format!("parse tracks sidecar {}", tracks_path.display()))?;
        graph.apply_track_store(&store);
    }

    Ok(graph)
}

/// Persists `graph.tracks` cleanly to `<scene>.tracks.json`.
pub fn save_track_store(scene_path: &Path, graph: &Graph) -> Result<()> {
    let tracks_path = track_store_path(scene_path);
    let json = serde_json::to_string_pretty(&graph.track_store())
        .context("serialize track store to JSON")?;
    std::fs::write(&tracks_path, json)
        .with_context(|| format!("write tracks sidecar {}", tracks_path.display()))?;
    Ok(())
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
    serde_json::from_str::<Graph>(&json)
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
