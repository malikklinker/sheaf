use sheaf_graph::{
    Graph, TrackId,
    signal::{Op, Signals},
    validate,
};
use std::{collections::HashMap, process::Command};

#[test]
fn python_scene_replays_live_ticks_independently_of_render_rate() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new("python3")
        .current_dir(&root)
        .arg("examples/reactive/scene.py")
        .env_remove("SHEAF_TAKE")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut graph: Graph = serde_json::from_slice(&output.stdout).unwrap();
    graph.bake_signals().unwrap();
    validate::compile(&graph, None).unwrap();
    assert_eq!(graph.track_store().tracks.len(), 1);
    let program = graph.signals.as_mut().unwrap();
    let energy = program.outputs[&TrackId::from("energy")];
    let line = program.source_line(energy).unwrap();
    let script = std::fs::read_to_string(root.join("examples/reactive/scene.py")).unwrap();
    assert!(
        script
            .lines()
            .nth(line as usize - 1)
            .unwrap()
            .contains("energy =")
    );
    assert_eq!(program.instruction_at_line(line), Some(energy));
    assert_eq!(program.instruction_at_line(0), None);
    let mut rt = program.runtime(&graph.tracks).unwrap();
    let mut expected = vec![];
    let mut recording = vec![];
    for tick in 0..121 {
        let bass = if tick % 40 == 0 { 0.75 } else { 0.0 };
        recording.push(bass);
        let live = HashMap::from([(TrackId::from("bass"), bass)]);
        let values = rt.step(&graph.tracks, &live).unwrap();
        expected.push(values[program.outputs[&TrackId::from("energy")]] as f32);
    }
    let take = std::env::temp_dir().join(format!(
        "sheaf-test-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let file = std::fs::File::create_new(&take).unwrap();
    let knob = vec![0.35; recording.len()];
    serde_json::to_writer(
        file,
        &serde_json::json!({"version":1,"hz":120,"inputs":{"bass":recording,"knob":knob}}),
    )
    .unwrap();
    let output = Command::new("python3")
        .current_dir(root)
        .arg("examples/reactive/scene.py")
        .env("SHEAF_TAKE", &take)
        .output()
        .unwrap();
    std::fs::remove_file(take).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut graph: Graph = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(graph.scene.mode, sheaf_graph::ExecutionMode::Timeline);
    graph.scene.fps = sheaf_graph::FrameRate::new(24, 1).unwrap();
    graph.bake_signals().unwrap();
    for i in (0..121).rev() {
        assert_eq!(
            graph.tracks[&TrackId::from("energy")].eval(i as f64 / 120.0),
            expected[i]
        );
    }
}

#[test]
fn rejects_invalid_edges_and_nonfinite_results() {
    let mut p = Signals {
        hz: 10,
        ops: vec![Op::Time, Op::Add(0, 1)],
        source_lines: vec![],
        outputs: Default::default(),
    };
    let tracks = Default::default();
    assert!(p.runtime(&tracks).is_err());
    p.ops[1] = Op::Div(0, 0);
    assert!(
        p.runtime(&tracks)
            .unwrap()
            .step(&tracks, &HashMap::new())
            .is_err()
    );
}

#[test]
fn temporal_operators_have_explicit_initial_conditions() {
    use Op::*;
    let p = Signals {
        hz: 2,
        ops: vec![
            Time,
            Integrate(0),
            Derivative(0),
            Delay(0, 1),
            Trigger(0, 0.5),
            Hold(0, 4),
        ],
        source_lines: vec![],
        outputs: Default::default(),
    };
    let tracks = Default::default();
    let mut rt = p.runtime(&tracks).unwrap();
    for expected in [
        [0.0; 6],
        [0.5, 0.125, 1.0, 0.0, 1.0, 0.5],
        [1.0, 0.5, 1.0, 0.5, 0.0, 0.5],
    ] {
        assert_eq!(rt.step(&tracks, &HashMap::new()).unwrap(), expected);
    }
}
