//! Exercise repeated, interrupted and non-monotone seeks on a single GPU device.
use anyhow::Result;
use sheaf_engine::{Backend, GpuOptions, RenderEngine, create_headless, read_rgba8};
use sheaf_graph::parse_str;
use std::path::Path;

#[test]
#[ignore = "requires a headless GPU adapter (Mesa llvmpipe works)"]
fn arbitrary_seeks_match_sequential_feedback() -> Result<()> {
    let graph = parse_str(
        r#"scene 128x128 @ 24fps, duration 1s
prev = feedback(state)
state = shader("increment.wgsl", prev: prev)
"#,
    )?;
    let (device, queue, _) = pollster::block_on(create_headless(&GpuOptions {
        backend: Backend::All,
        allow_software: true,
        ..Default::default()
    }))?;
    let mut engine = RenderEngine::new(device, queue);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let plan = engine.prepare(&graph, &root, None)?;
    let mut reference = vec![];
    for i in 0..=7 {
        let frame = engine.render_prepared(&plan, graph.scene.fps.sample(i), 1.0)?;
        reference.push(read_rgba8(
            &engine.device,
            &engine.queue,
            &frame.texture,
            frame.size,
        )?);
    }
    assert!(reference.windows(2).all(|pair| pair[0] != pair[1]));
    for i in [3, 6, 2, 2, 3, 0, 7] {
        let frame = engine.render_replayed(&plan, i, 1.0)?;
        let pixels = read_rgba8(&engine.device, &engine.queue, &frame.texture, frame.size)?;
        assert!(pixels == reference[i as usize], "mismatch at frame {i}");
    }

    engine.render_replayed(&plan, 2, 0.5)?;
    let scaled_back = engine.render_replayed(&plan, 4, 1.0)?;
    assert!(
        read_rgba8(
            &engine.device,
            &engine.queue,
            &scaled_back.texture,
            scaled_back.size
        )? == reference[4]
    );

    // A direct render at frame five with reset history cannot seed replay at six.
    engine.reset_feedback();
    engine.render_prepared(&plan, graph.scene.fps.sample(5), 1.0)?;
    let after_reset = engine.render_replayed(&plan, 6, 1.0)?;
    assert!(
        read_rgba8(
            &engine.device,
            &engine.queue,
            &after_reset.texture,
            after_reset.size
        )? == reference[6]
    );
    assert!(engine.render_replayed(&plan, 24, 1.0).is_err());
    Ok(())
}
