//! Shared scene dependency discovery and change detection for Studio and CLI watch.
use crate::loader::track_store_path;
use sheaf_graph::{Graph, NodeKind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Include missing files so a newly created sidecar also triggers a reload.
pub fn watched_files(scene_path: &Path, base_dir: &Path, graph: &Graph) -> Vec<PathBuf> {
    let mut paths = vec![scene_path.to_path_buf(), track_store_path(scene_path)];
    for clip in &graph.audio {
        paths.push(base_dir.join(&clip.path));
    }
    for node in &graph.nodes {
        match &node.kind {
            NodeKind::Shader { path, .. } if path.starts_with(crate::presets::PREFIX) => {}
            NodeKind::Shader { path, .. } | NodeKind::Overlay { path, .. } => {
                paths.push(base_dir.join(path));
            }
            NodeKind::Text {
                font: Some(path), ..
            } => {
                paths.push(base_dir.join(path));
            }
            _ => {}
        }
    }
    paths
}

pub type FileStamps = HashMap<PathBuf, (SystemTime, u64)>;

pub fn collect_stamps(paths: &[PathBuf]) -> FileStamps {
    let mut map = HashMap::new();
    for p in paths {
        if let Ok(meta) = std::fs::metadata(p)
            && let Ok(mtime) = meta.modified()
        {
            map.insert(p.clone(), (mtime, meta.len()));
        }
    }
    map
}
