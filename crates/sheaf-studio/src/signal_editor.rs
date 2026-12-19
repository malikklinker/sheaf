//! One-hop signal explorer. Upstream and downstream links are navigable even
//! when the intermediate instructions have no published track of their own.
use super::*;
use sheaf_graph::signal::{Op, Signals};

pub(super) fn output(s: &StudioState, id: &TrackId) -> Option<usize> {
    s.graph.signals.as_ref()?.outputs.get(id).copied()
}

pub(super) fn open_track(s: &mut StudioState, id: &TrackId) {
    s.selected_track = Some(id.clone());
    s.selected_key = None;
    s.signal_socket = None;
    s.signal_focus = output(s, id);
    s.drawer_mode = if s.signal_focus.is_some() {
        AnimDrawerMode::Signals
    } else {
        AnimDrawerMode::Curve
    };
}

pub(super) fn open(s: &mut StudioState) {
    let Some(p) = &s.graph.signals else { return };
    let root = s
        .selected_track
        .as_ref()
        .filter(|id| p.outputs.contains_key(*id))
        .or_else(|| p.outputs.keys().next())
        .cloned();
    if let Some(id) = root {
        open_track(s, &id);
    }
}

// Keep operand slot extraction and mutation together. Scalar parameters such as
// a delay length or seed must never be interpreted as graph links.
fn sockets(op: &mut Op) -> [Option<&mut usize>; 2] {
    use Op::*;
    match op {
        Add(a, b)
        | Sub(a, b)
        | Mul(a, b)
        | Div(a, b)
        | Pow(a, b)
        | Mod(a, b)
        | Min(a, b)
        | Max(a, b)
        | Hold(a, b) => [Some(a), Some(b)],
        Sin(a)
        | Cos(a)
        | Abs(a)
        | Exp(a)
        | Floor(a)
        | Smooth(a, _)
        | Integrate(a)
        | Derivative(a)
        | Delay(a, _)
        | Threshold(a, _)
        | Trigger(a, _)
        | Decay(a, _)
        | Spring(a, _, _) => [Some(a), None],
        Time | Const(_) | Track(_) | Input(_, _) | Noise(_) => [None, None],
    }
}

fn links(op: &Op) -> [Option<usize>; 2] {
    // Input may contain an entire take. Never copy it to inspect edges.
    if matches!(op, Op::Input(..) | Op::Track(_)) {
        return [None, None];
    }
    sockets(&mut op.clone()).map(|v| v.copied())
}

fn rewire(p: &Signals, index: usize, slot: usize, src: usize) -> Option<Op> {
    if src >= index {
        return None;
    }
    let op = p.ops.get(index)?;
    if links(op).get(slot).copied().flatten()? == src {
        return None;
    }
    let mut edited = op.clone();
    *sockets(&mut edited)[slot].take()? = src;
    Some(edited)
}

fn label(p: &Signals, i: usize) -> String {
    use Op::*;
    let kind = match &p.ops[i] {
        Input(id, _) => return format!("#{i}  Input · {id}"),
        Track(id) => return format!("#{i}  Track · {id}"),
        Const(v) => return format!("#{i}  Constant · {v:.4}"),
        Noise(seed) => return format!("#{i}  Noise · {seed}"),
        Time => "Time",
        Add(..) => "Add",
        Sub(..) => "Subtract",
        Mul(..) => "Multiply",
        Div(..) => "Divide",
        Mod(..) => "Modulo",
        Pow(..) => "Power",
        Min(..) => "Minimum",
        Max(..) => "Maximum",
        Sin(_) => "Sine",
        Cos(_) => "Cosine",
        Abs(_) => "Absolute",
        Exp(_) => "Exponential",
        Floor(_) => "Floor",
        Smooth(..) => "Smooth",
        Integrate(_) => "Integral",
        Derivative(_) => "Derivative",
        Delay(..) => "Delay",
        Threshold(..) => "Threshold",
        Trigger(..) => "Trigger",
        Decay(..) => "Decay",
        Spring(..) => "Spring",
        Hold(..) => "Sample and hold",
    };
    if let Some((id, _)) = p.outputs.iter().find(|(_, n)| **n == i) {
        format!("#{i}  {kind} · {id}")
    } else {
        format!("#{i}  {kind}")
    }
}

fn controls(t: &StudioTheme, i: usize, op: &Op) -> El {
    use Op::*;
    let panel = col().w_full().gap(5.);
    let parameter = |name: &'static str, value: f64, inc: f64, make: fn(&mut Op, f64)| {
        let mut line = row()
            .key(name)
            .w_full()
            .center_y()
            .gap(4.)
            .child(text(name).font(TS_MICRO).color(t.subtext))
            .child(spacer().grow(1.))
            .child(text(format!("{value:.5}")).font(TS_DETAIL).color(t.text));
        for (key, delta) in [("−", -inc), ("+", inc)] {
            let mut updated = op.clone();
            make(&mut updated, value + delta);
            line = line.child(mini_step(t, key, key, move |s| {
                s.edit_signal(i, updated.clone())
            }));
        }
        col()
            .key(name)
            .w_full()
            .gap(1.)
            .child(line)
            .child(text(format!("Step {inc}")).font(TS_MICRO).color(t.muted))
    };
    match *op {
        Const(v) => panel.child(parameter("Value", v, 0.01, |op, x| *op = Const(x))),
        Smooth(_, v) | Decay(_, v) => panel.child(parameter("Seconds", v, 0.005, |op, x| {
            if let Smooth(_, v) | Decay(_, v) = op {
                *v = x.max(0.0001)
            }
        })),
        Trigger(_, v) | Threshold(_, v) => panel.child(parameter("Level", v, 0.01, |op, x| {
            if let Trigger(_, v) | Threshold(_, v) = op {
                *v = x
            }
        })),
        Delay(_, ticks) => panel.child(parameter("Ticks", ticks as f64, 1., |op, x| {
            if let Delay(_, v) = op {
                *v = x.max(1.) as usize
            }
        })),
        Spring(_, k, d) => panel
            .child(parameter("Stiffness", k, 1., |op, x| {
                if let Spring(_, v, _) = op {
                    *v = x.max(0.01)
                }
            }))
            .child(parameter("Damping", d, 0.5, |op, x| {
                if let Spring(_, _, v) = op {
                    *v = x.max(0.)
                }
            })),
        Track(ref id) => {
            let id = id.clone();
            panel.child(handle_pill(
                t,
                "track-source",
                "Open source track",
                true,
                move |s| open_track(s, &id),
            ))
        }
        Input(_, ref samples) => panel.child(
            text(if samples.len() == 1 {
                format!("Fallback · {:.4}", samples[0])
            } else {
                format!("Recorded · {} ticks", samples.len())
            })
            .font(TS_DETAIL)
            .color(t.subtext),
        ),
        _ => panel.child(
            text(match op {
                Add(..) => "A + B",
                Sub(..) => "A − B",
                Mul(..) => "A × B",
                Div(..) => "A / B",
                Pow(..) => "A ^ B",
                Mod(..) => "A mod B",
                Min(..) => "min(A, B)",
                Max(..) => "max(A, B)",
                Sin(_) => "sin(A)",
                Cos(_) => "cos(A)",
                Abs(_) => "|A|",
                Exp(_) => "exp(A)",
                Floor(_) => "floor(A)",
                Integrate(_) => "Trapezoidal integral from zero",
                Derivative(_) => "Backward difference per second",
                Hold(..) => "Capture on the rising edge of Gate",
                Time => "Elapsed seconds",
                Noise(_) => "Uniform noise from 0 to 1",
                _ => unreachable!(),
            })
            .font(TS_DETAIL)
            .color(t.subtext),
        ),
    }
}

/// Render-pass parameters directly driven by the published signal.
fn bindings(node: &NodeKind, id: &TrackId) -> Vec<String> {
    use NodeKind::*;
    let mut fields = Vec::new();
    let mut check = |name: &str, expr: &sheaf_graph::ParamExpr| {
        if expr.track_id() == Some(id) {
            fields.push(name.to_owned());
        }
    };
    match node {
        Shader { params, .. } => {
            for (field, expr) in params {
                check(field, expr)
            }
        }
        Switch { selector, .. } => check("selector", selector),
        Composite { layers, .. } => {
            for (i, layer) in layers.iter().enumerate() {
                if layer.opacity.track_id() == Some(id) {
                    fields.push(format!("layer[{i}].opacity"));
                }
            }
        }
        Text {
            size,
            pos,
            color,
            opacity,
            reveal,
            ..
        } => {
            check("size", size);
            check("pos", pos);
            check("color", color);
            check("opacity", opacity);
            check("reveal", reveal);
        }
        Typst {
            pos,
            scale,
            opacity,
            reveal,
            ..
        } => {
            check("pos", pos);
            check("scale", scale);
            check("opacity", opacity);
            check("reveal", reveal);
        }
        Overlay {
            pos,
            scale,
            opacity,
            ..
        } => {
            check("pos", pos);
            check("scale", scale);
            check("opacity", opacity);
        }
        Feedback { .. } => {}
    }
    fields
}

/// Keep the current output visible while adjusting a modifier.
fn scope(s: &StudioState, track: &Track) -> El {
    let t = &s.theme;
    let duration = s.graph.scene.duration.max(1e-6);
    let history = s.live.history.get(&track.id).filter(|h| !h.is_empty());
    let sample = |u: f32| {
        history.map_or_else(
            || track.eval(u as f64 * duration),
            |h| h[(u * (h.len() - 1) as f32).round() as usize],
        )
    };
    let values: Vec<_> = (0..=160).map(|i| sample(i as f32 / 160.)).collect();
    let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let y = |v: f32| 28. - (v - 0.5 * (hi + lo)) * 44. / (hi - lo).max(1e-6);
    let u = if history.is_some() {
        1.
    } else {
        (s.current_sample().seconds() / duration).clamp(0., 1.) as f32
    };
    let x = 4. + u * 240.;
    let points: Vec<_> = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| [4. + i as f32 * 1.5, y(v)])
        .collect();
    let mut area = points.clone();
    area.extend([[244., 56.], [4., 56.]]);
    let shape = Shape::new()
        .view_box(248., 56.)
        .fill(area, t.accent.alpha(0.10))
        .stroke(points, 1.5, t.accent)
        .line([x, 0.], [x, 56.], 1., LineCap::Butt, t.text.alpha(0.5))
        .rounded_rect(
            [x - 2.5, y(sample(u)).clamp(3., 53.) - 2.5, 5., 5.],
            2.5,
            t.text,
        );
    let id = track.id.clone();
    el().w_full()
        .h(56.)
        .radius(4.)
        .fill(t.bg)
        .hover_fill(t.overlay)
        .shape(shape)
        .on_press(move |s: &mut StudioState| {
            s.selected_track = Some(id.clone());
            s.selected_key = None;
            s.drawer_mode = AnimDrawerMode::Curve;
        })
}

fn arrow(t: &StudioTheme) -> El {
    let glyph = Shape::new()
        .view_box(30., 16.)
        .line([0., 8.], [27., 8.], 1.5, LineCap::Round, t.accent)
        .stroke([[21., 3.], [27., 8.], [21., 13.]], 1.5, t.accent);
    el().size(30., 16.).shape(glyph)
}

fn section(t: &StudioTheme, title: &str) -> El {
    col()
        .w(0.)
        .grow(1.)
        .min_h(0.)
        .h_full()
        .gap(6.)
        .child(text(title.to_owned()).font(TS_SECTION).color(t.muted))
}

pub(super) fn view(s: &StudioState) -> El {
    let t = &s.theme;
    let Some(p) = &s.graph.signals else {
        return text("Open a scene with signals.").color(t.muted);
    };
    let Some(i) = s
        .signal_focus
        .filter(|i| *i < p.ops.len())
        .or_else(|| s.selected_track.as_ref().and_then(|id| output(s, id)))
        .or_else(|| p.outputs.values().next().copied())
    else {
        return text("No published signals").color(t.muted);
    };
    let op = &p.ops[i];
    let socket = s.signal_socket.filter(|(dst, _)| *dst == i);
    let mut left = section(
        t,
        if socket.is_some() {
            "CHOOSE AN EARLIER SOURCE"
        } else {
            "INPUTS"
        },
    );
    if let Some((_, slot)) = socket {
        let mut list = col()
            .key(format!("choose-{i}-{slot}"))
            .gap(3.)
            .w_full()
            .min_h(0.)
            .grow(1.)
            .scroll(ScrollSpec::default());
        let current = links(op)[slot];
        for src in (0..i).rev() {
            let active = current == Some(src);
            list = list.child(switch_branch_btn(
                t,
                &format!("src-{src}"),
                &format_pass_subtitle(&label(p, src), 32),
                active,
                move |s| {
                    s.signal_socket = None;
                    if let Some(edit) = s
                        .graph
                        .signals
                        .as_ref()
                        .and_then(|p| rewire(p, i, slot, src))
                    {
                        s.edit_signal(i, edit);
                    }
                },
            ));
        }
        left = left
            .child(list)
            .child(handle_pill(t, "cancel", "Cancel", false, |s| {
                s.signal_socket = None
            }));
    } else {
        let edges = links(op);
        if edges[0].is_none() {
            left = left.child(text("Source").font(TS_LABEL).color(t.subtext));
        }
        for (slot, src) in edges.into_iter().enumerate() {
            let Some(src) = src else { continue };
            let port = match (op, slot) {
                (Op::Hold(..), 0) => "Sample",
                (Op::Hold(..), 1) => "Gate",
                (_, 0) => "A",
                _ => "B",
            };
            let mut header = row()
                .w_full()
                .center_y()
                .justify_between()
                .child(text(port).font(TS_MICRO).color(t.accent));
            if i > 1 {
                header = header.child(handle_pill(t, "change", "Change source", false, move |s| {
                    s.signal_socket = Some((i, slot))
                }));
            }
            left = left.child(col().key(port).w_full().gap(2.).child(header).child(
                switch_branch_btn(
                    t,
                    "open-input",
                    &format_pass_subtitle(&label(p, src), 32),
                    false,
                    move |s| s.signal_focus = Some(src),
                ),
            ));
        }
    }
    let mut center = col()
        .key("focused-op")
        .w(274.)
        .h_full()
        .gap(6.)
        .px(12.)
        .py(8.)
        .fill(t.elevated)
        .radius(8.)
        .border(1., t.accent.alpha(0.42))
        .child(
            text(format_pass_subtitle(&label(p, i), 32))
                .font(TS_LABEL)
                .color(t.accent),
        );
    if let Some(line) = p.source_line(i)
        && s.scene_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("py"))
    {
        center = center.child(
            text(format!("F4 opens Python line {line}"))
                .font(TS_MICRO)
                .color(t.muted),
        );
    }
    center = center.child(controls(t, i, op));
    if !matches!(op, Op::Spring(..))
        && let Some((id, _)) = p.outputs.iter().find(|(_, n)| **n == i)
        && let Some(track) = s.graph.tracks.get(id)
    {
        center = center.child(spacer().grow(1.)).child(scope(s, track));
    }
    let mut list = col()
        .key(format!("downstream-{i}"))
        .gap(4.)
        .min_h(0.)
        .grow(1.)
        .w_full()
        .scroll(ScrollSpec::default());
    let mut count = 0;
    for (dst, consumer) in p.ops.iter().enumerate().skip(i + 1) {
        if links(consumer).contains(&Some(i)) {
            count += 1;
            list = list.child(switch_branch_btn(
                t,
                &format!("dst-{dst}"),
                &format_pass_subtitle(&label(p, dst), 32),
                false,
                move |s| {
                    s.signal_socket = None;
                    s.signal_focus = Some(dst);
                },
            ));
        }
    }
    for (id, idx) in &p.outputs {
        if *idx != i {
            continue;
        }
        let value = s.live.values.get(id).copied().or_else(|| {
            s.graph
                .tracks
                .get(id)
                .map(|track| track.eval(s.current_sample().seconds()))
        });
        let track = id.clone();
        if let Some(value) = value {
            count += 1;
            list = list.child(switch_branch_btn(
                t,
                &format!("view-{id}"),
                &format!(
                    "Scope · {}  {value:.4}",
                    format_pass_subtitle(id.as_str(), 14)
                ),
                true,
                move |s| {
                    s.selected_track = Some(track.clone());
                    s.selected_key = None;
                    s.drawer_mode = AnimDrawerMode::Curve;
                },
            ));
        }
        for node in &s.graph.nodes {
            for field in bindings(&node.kind, id) {
                count += 1;
                let pass = node.id.clone();
                let name = format!("{pass}.{field}");
                list = list.child(switch_branch_btn(
                    t,
                    &format!("param-{name}"),
                    &format_pass_subtitle(&name, 32),
                    false,
                    move |s| s.selected_node = pass.clone(),
                ));
            }
        }
    }
    if count == 0 {
        list = list.child(text("Unused").font(TS_LABEL).color(t.muted));
    }
    let right = section(t, "OUTPUTS").child(list);
    row()
        .key("signal-flow")
        .w_full()
        .min_h(0.)
        .grow(1.)
        .gap(10.)
        .px(16.)
        .py(10.)
        .center_y()
        .child(left)
        .child(arrow(t))
        .child(center)
        .child(arrow(t))
        .child(right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewiring_preserves_delay_length_and_prevents_cycles() {
        let p = Signals {
            hz: 120,
            ops: vec![Op::Time, Op::Const(1.), Op::Delay(0, 120), Op::Hold(2, 1)],
            outputs: Default::default(),
            source_lines: Vec::new(),
        };
        assert_eq!(rewire(&p, 2, 0, 1), Some(Op::Delay(1, 120)));
        assert_eq!(rewire(&p, 2, 1, 1), None);
        assert_eq!(rewire(&p, 3, 1, 0), Some(Op::Hold(2, 0)));
        assert_eq!(rewire(&p, 2, 0, 2), None);
        assert_eq!(rewire(&p, 2, 0, 3), None);
        assert_eq!(rewire(&p, 1, 0, 0), None);
        assert_eq!(rewire(&p, 2, 0, 0), None);
    }

    #[test]
    fn inspector_lists_only_matching_parameters() {
        use sheaf_graph::ParamExpr;
        let id = TrackId::from("phase");
        let param = ParamExpr::Track(id.clone());
        let pass = NodeKind::Overlay {
            path: "image.png".into(),
            pos: param.clone(),
            opacity: ParamExpr::Track(TrackId::from("gain")),
            scale: param,
        };
        assert_eq!(bindings(&pass, &id), ["pos", "scale"]);
    }
}
