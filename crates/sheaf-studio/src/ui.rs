//! Obsidian-inspired native Rune UI for `sheaf-studio`:
//! full-width toolbar, borderless pass & track lists, OLED canvas,
//! hairline-separated Naga inspector with non-destructive keyframing diamonds,
//! collapsible Dopesheet, and interactive GPU `Shape` Blender F-Curve Graph Editor.

#[path = "signal_editor.rs"]
mod signal_editor;

use crate::compositor::VIEWPORT_SLOT;
use crate::state::{AnimDrawerMode, GRAPH_CARD_H, GRAPH_CARD_W, NodeParamTarget, StudioState};
use crate::theme::StudioTheme;
use rune::tok::TextStyle;
use rune::{Color, Cx, Drag, El, LineCap, Phase, ScrollSpec, Shape, col, el, row, spacer, text};
use sheaf_graph::{
    ExecutionMode, Graph, HandleMode, Interp, NodeId, NodeKind, ParamValue, TextAlign, Track,
    TrackId, TrackKind,
};
use std::collections::{HashMap, HashSet};

const TS_WORDMARK: TextStyle = TextStyle::new(17.0, 700.0);
const TS_SECTION: TextStyle = TextStyle::new(11.5, 600.0);
const TS_ROW: TextStyle = TextStyle::new(14.0, 500.0);
const TS_LABEL: TextStyle = TextStyle::new(13.0, 500.0);
const TS_BTN: TextStyle = TextStyle::new(12.5, 500.0);
const TS_DETAIL: TextStyle = TextStyle::new(12.5, 500.0);
const TS_MICRO: TextStyle = TextStyle::new(11.5, 450.0);

const CURVE_VB_W: f32 = 840.0;
const CURVE_VB_H: f32 = 172.0;

fn accent_fg(t: &StudioTheme) -> Color {
    let lum = 0.2126 * t.accent.r + 0.7152 * t.accent.g + 0.0722 * t.accent.b;
    if lum > 0.36 { t.bg } else { Color::WHITE }
}

/// Replaces math glyphs absent from some UI fonts and caps subtitle width.
fn format_pass_subtitle(raw: &str, max_chars: usize) -> String {
    let cleaned = raw
        .replace('∨', "v")
        .replace('∘', "o")
        .replace('⊆', "<=")
        .replace('⟨', "<")
        .replace('⟩', ">")
        .replace('∮', "int")
        .replace('∪', "U")
        .replace('≅', "~=")
        .replace('⟹', "=>")
        .replace('≠', "!=")
        .replace('∈', "in");
    if cleaned.chars().count() <= max_chars {
        cleaned
    } else {
        let mut out: String = cleaned.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn scalar_frac(val: &ParamValue, lo: f32, hi: f32) -> f32 {
    let span = hi - lo;
    if !span.is_finite() || span.abs() <= 1e-6 {
        return 0.0;
    }
    let raw = match *val {
        ParamValue::Float(v) => v,
        ParamValue::Int(v) => v as f32,
        ParamValue::Uint(v) => v as f32,
        _ => return 0.0,
    };
    ((raw - lo) / span).clamp(0.0, 1.0)
}

fn format_compact_f32(v: f32) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let s = format!("{v:.3}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn format_param_value(val: &ParamValue) -> String {
    match val {
        ParamValue::Float(v) => format_compact_f32(*v),
        ParamValue::Vec2([x, y]) => {
            format!("[{}, {}]", format_compact_f32(*x), format_compact_f32(*y))
        }
        ParamValue::Vec3([x, y, z]) => format!(
            "[{}, {}, {}]",
            format_compact_f32(*x),
            format_compact_f32(*y),
            format_compact_f32(*z)
        ),
        ParamValue::Vec4([x, y, z, w]) | ParamValue::Color([x, y, z, w]) => format!(
            "[{}, {}, {}, {}]",
            format_compact_f32(*x),
            format_compact_f32(*y),
            format_compact_f32(*z),
            format_compact_f32(*w)
        ),
        other => format!("{other}"),
    }
}

pub fn view(s: &StudioState, _: &mut Cx<StudioState>) -> El {
    let t = &s.theme;
    let mut root = col()
        .key("studio-root")
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(t.bg)
        .child(header_strip(s));

    if !s.live.status.is_empty() {
        root = root.child(text(s.live.status.clone()).font(TS_MICRO).color(t.accent));
    }
    if let Some(err) = s.document_error.as_ref().or(s.last_error.as_ref()) {
        let line = err.lines().next().unwrap_or(err.as_str()).to_string();
        root = root.child(
            row()
                .key("error-banner")
                .w_full()
                .h(28.0)
                .px(14.0)
                .center_y()
                .fill(t.danger.alpha(0.14))
                .border_sides([0.0, 0.0, 1.0, 0.0], t.danger.alpha(0.35))
                .child(
                    text(format!("error: {line}"))
                        .key("err-text")
                        .font(TS_MICRO)
                        .color(t.danger),
                ),
        );
    }

    if s.focus_mode {
        return root.child(viewport_panel(s)).child(transport_bar(s));
    }

    let workspace = row()
        .key("workspace")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(pass_graph_panel(s))
        .child(viewport_panel(s))
        .child(inspector_panel(s));

    root = root.child(workspace);

    if s.drawer_mode != AnimDrawerMode::Collapsed {
        root = root.child(animation_drawer(s));
    }

    root.child(transport_bar(s))
}

fn header_strip(s: &StudioState) -> El {
    let t = &s.theme;
    let scene_name = s
        .scene_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("scene.sheaf");

    let is_stateful = s.graph.scene.mode == ExecutionMode::Stateful;

    let document = if scene_name.starts_with("scene.") {
        s.scene_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or(scene_name)
    } else {
        scene_name
    };
    let mut mark = Shape::new().view_box(26., 26.);
    for i in 0..5 {
        let offset = (i as f32 - 2.) * 4.5;
        let points: Vec<_> = (0..=24)
            .map(|step| {
                let y = step as f32 / 24.;
                [
                    13. + offset * (y * std::f32::consts::PI).cos(),
                    2. + y * 22.,
                ]
            })
            .collect();
        mark = mark.stroke(points, 1.45, t.text);
    }
    let mut bar = row()
        .key("header-strip")
        .w_full()
        .h(52.)
        .px(16.)
        .gap(13.)
        .center_y()
        .fill(t.surface)
        .border_sides([0., 0., 1., 0.], t.border())
        .child(
            row()
                .key("theme")
                .gap(7.)
                .center_y()
                .on_press(|s: &mut StudioState| s.cycle_theme())
                .child(el().size(26., 26.).shape(mark))
                .child(text("sheaf").font(TS_WORDMARK).color(t.text)),
        )
        .child(v_divider(t, 20.))
        .child(
            text(format_pass_subtitle(document, 22))
                .font(TS_ROW)
                .color(t.text),
        )
        .child(
            text(format!(
                "{} × {}   {} fps",
                s.graph.scene.width, s.graph.scene.height, s.graph.scene.fps
            ))
            .font(TS_MICRO)
            .color(t.muted),
        );
    if let Some(insp) = &s.inspect_node {
        bar = bar.child(
            el().key("route-pill")
                .px(7.)
                .py(4.)
                .radius(4.)
                .fill(t.accent.alpha(0.11))
                .on_press(|s: &mut StudioState| s.set_inspect_node(None))
                .child(
                    text(format!("{}   ×", format_pass_subtitle(&insp.0, 14)))
                        .font(TS_DETAIL)
                        .color(t.accent),
                ),
        );
    }
    bar = bar.child(spacer().grow(1.));
    let mut actions = row()
        .key("hdr-actions")
        .center_y()
        .gap(2.0)
        .child(ghost_pill(
            t,
            "mode-btn",
            if is_stateful { "Stateful" } else { "Timeline" },
            is_stateful,
            |s| s.toggle_execution_mode(),
        ));
    if is_stateful {
        actions = actions
            .child(ghost_pill(
                t,
                "mic-btn",
                if s.audio.is_live_input_active() {
                    "Mic ●"
                } else {
                    "Mic"
                },
                s.audio.is_live_input_active(),
                |s| s.toggle_live_audio(),
            ))
            .child(
                el().key("mic-dev-btn")
                    .px(6.0)
                    .py(3.5)
                    .radius(4.0)
                    .fill(t.elevated)
                    .hover_fill(t.hover_bg())
                    .on_press(|s: &mut StudioState| s.cycle_audio_input_device())
                    .child(
                        text(s.audio.selected_device_label())
                            .font(TS_MICRO)
                            .color(t.subtext),
                    ),
            );
    }
    actions = actions.child(ghost_pill(
        t,
        "scale-btn",
        if s.preview_scale < 0.99 {
            "½×"
        } else {
            "1×"
        },
        s.preview_scale < 0.99,
        |s| s.toggle_preview_scale(),
    ));
    if !s.focus_mode {
        if s.drawer_mode == AnimDrawerMode::Collapsed {
            actions = actions
                .child(ghost_pill(t, "graph-btn", "Graph", false, |s| {
                    s.drawer_mode = AnimDrawerMode::Graph
                }))
                .child(ghost_pill(t, "dope-btn", "Dopesheet", false, |s| {
                    s.drawer_mode = AnimDrawerMode::Dopesheet
                }))
                .child(ghost_pill(t, "curve-btn", "Curve", false, |s| {
                    s.drawer_mode = AnimDrawerMode::Curve
                }));
        } else {
            actions = actions.child(ghost_pill(t, "close-drawer", "Hide editor", false, |s| {
                s.drawer_mode = AnimDrawerMode::Collapsed
            }));
        }
    }
    actions = actions
        .child(v_divider(t, 16.))
        .child(ghost_pill(
            t,
            "focus",
            if s.focus_mode { "Exit focus" } else { "Focus" },
            s.focus_mode,
            |s| s.focus_mode = !s.focus_mode,
        ))
        .child(ghost_pill(t, "reload-btn", "Reload", false, |s| {
            s.reload_from_disk();
        }))
        .child(
            el().key("save")
                .px(16.)
                .py(6.)
                .radius(5.)
                .fill(if s.dirty { t.accent } else { t.overlay })
                .hover_brightness(1.18)
                .on_press(|s: &mut StudioState| s.save_scene())
                .child(
                    text(if s.dirty { "Save •" } else { "Save" })
                        .font(TS_BTN)
                        .color(if s.dirty { accent_fg(t) } else { t.text }),
                ),
        );
    bar.child(actions)
}

fn pass_symbol(kind: &NodeKind, color: Color) -> El {
    let mut glyph = Shape::new().view_box(20., 20.);
    match kind {
        NodeKind::Shader { .. } => {
            for j in [0., 4., 8.] {
                glyph = glyph.stroke(
                    [[2., 8. + j], [7., 4. + j], [13., 8. + j], [18., 4. + j]],
                    1.35,
                    color,
                );
            }
        }
        NodeKind::Typst { .. } | NodeKind::Text { .. } => {
            glyph = glyph
                .stroke([[3., 7.], [3., 4.], [17., 4.], [17., 7.]], 1.6, color)
                .line([10., 4.], [10., 16.], 1.6, LineCap::Butt, color)
                .line([6., 16.], [14., 16.], 1.6, LineCap::Butt, color);
        }
        NodeKind::Composite { .. } => {
            glyph = glyph.stroke_with(
                [[2., 7.], [10., 3.], [18., 7.], [10., 11.]],
                true,
                1.4,
                LineCap::Round,
                color,
            );
            for y in [10.5, 14.] {
                glyph = glyph.stroke([[2., y], [10., y + 4.], [18., y]], 1.4, color);
            }
        }
        _ => {
            glyph = glyph.stroke_with(
                [[2., 10.], [10., 2.], [18., 10.], [10., 18.]],
                true,
                1.5,
                LineCap::Round,
                color,
            )
        }
    }
    el().size(18., 18.).shape(glyph)
}

fn pass_graph_panel(s: &StudioState) -> El {
    let t = &s.theme;
    let active_view_id = s.inspect_node.as_ref().unwrap_or(&s.graph.output);

    let mut list = col()
        .key("pass-list")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(2.0)
        .scroll(ScrollSpec::default());

    for pass in &s.compiled.passes {
        let Some(node) = s.graph.node(&pass.id) else {
            continue;
        };
        let node_id = node.id.clone();
        let is_selected = node_id == s.selected_node;
        let is_viewed = &node_id == active_view_id;

        let subtitle = match &node.kind {
            NodeKind::Shader { path, .. } => {
                if let Some(draw) = s.reflected.get(&node_id).and_then(|shader| shader.ribbons) {
                    format!("{} × {} segments", draw.instances, draw.segments)
                } else {
                    path.strip_prefix("shaders/").unwrap_or(path).to_owned()
                }
            }
            NodeKind::Composite { base, layers } => format!(
                "{base} + {} layer{}",
                layers.len(),
                if layers.len() == 1 { "" } else { "s" }
            ),
            NodeKind::Text { content, .. } => content.replace('\n', " "),
            NodeKind::Typst { ppi, .. } => format!("Typst · {ppi:.0} ppi"),
            NodeKind::Overlay { path, .. } => {
                path.strip_prefix("overlays/").unwrap_or(path).to_owned()
            }
            NodeKind::Feedback { source, .. } => format!("Previous · {source}"),
            NodeKind::Switch { cases, default, .. } => {
                let branch = s
                    .resolved_switch_index(&node_id)
                    .and_then(|idx| cases.get(idx))
                    .unwrap_or(default);
                format!("{branch} · {} cases", cases.len())
            }
        };

        let sel_id = node_id.clone();
        let view_id = node_id.clone();

        let ink = if is_selected { t.accent } else { t.subtext };
        let row_el = row()
            .key(format!("pass-row-{}", node_id.0))
            .w_full()
            .px(9.)
            .py(9.)
            .center_y()
            .gap(10.)
            .radius(5.)
            .fill(if is_selected {
                t.accent.alpha(0.095)
            } else {
                Color::TRANSPARENT
            })
            .hover_fill(t.hover_bg())
            .on_press(move |s: &mut StudioState| s.selected_node = sel_id.clone())
            .child(pass_symbol(&node.kind, ink))
            .child(
                col()
                    .gap(3.)
                    .grow(1.)
                    .min_w(0.)
                    .child(
                        text(format_pass_subtitle(&node_id.0, 17))
                            .font(TS_ROW)
                            .color(ink),
                    )
                    .child(
                        text(format_pass_subtitle(&subtitle, 19))
                            .font(TS_MICRO)
                            .color(t.muted),
                    ),
            )
            .child(
                el().key("view-toggle")
                    .px(6.)
                    .py(4.)
                    .radius(4.)
                    .fill(if is_viewed {
                        t.accent.alpha(0.15)
                    } else {
                        Color::TRANSPARENT
                    })
                    .hover_fill(t.overlay)
                    .on_press(move |s: &mut StudioState| {
                        if s.inspect_node.as_ref() == Some(&view_id) || view_id == s.graph.output {
                            s.set_inspect_node(None);
                        } else {
                            s.set_inspect_node(Some(view_id.clone()));
                        }
                    })
                    .child(
                        text(if is_viewed { "Live" } else { "View" })
                            .font(TS_BTN)
                            .color(if is_viewed { t.accent } else { t.muted }),
                    ),
            );
        list = list.child(row_el);
    }

    let mut panel = col()
        .key("pass-graph-panel")
        .w(244.0)
        .h_full()
        .min_h(0.0)
        .px(10.0)
        .py(12.0)
        .gap(8.0)
        .fill(t.surface)
        .border_sides([0.0, 1.0, 0.0, 0.0], t.hairline())
        .child(
            row()
                .key("pg-header")
                .w_full()
                .px(6.0)
                .center_y()
                .justify_between()
                .child(text("PASSES").font(TS_SECTION).color(t.subtext))
                .child(
                    text(format!(
                        "{} / {}",
                        s.last_pass_count,
                        s.compiled.passes.len()
                    ))
                    .font(TS_MICRO)
                    .color(t.subtext),
                ),
        )
        .child(list);

    if !s.graph.tracks.is_empty() {
        let cur_t = s.current_sample().seconds();
        let mut tlist = col()
            .key("track-list")
            .w_full()
            .gap(2.0)
            .max_h(168.0)
            .scroll(ScrollSpec::default());

        for (tid, track) in &s.graph.tracks {
            let is_sel = s.selected_track.as_ref() == Some(tid);
            let kind_str = match &track.kind {
                TrackKind::Curve(c) => format!("{}k", c.keys.len()),
                TrackKind::Sampled(_) if signal_editor::output(s, tid).is_some() => {
                    "fx".to_string()
                }
                TrackKind::Sampled(_) => "lut".to_string(),
            };
            let val_now = s
                .live
                .values
                .get(tid)
                .copied()
                .unwrap_or_else(|| track.eval(cur_t));
            let dur = s.graph.scene.duration;
            let points: Vec<_> = if let Some(history) = s.live.history.get(tid) {
                (0..33)
                    .map(|i| history[i * (history.len() - 1) / 32])
                    .collect()
            } else {
                (0..=32).map(|i| track.eval(dur * i as f64 / 32.)).collect()
            };
            let lo = points.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = points.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let preview = Shape::new().view_box(48., 16.).stroke(
                points
                    .iter()
                    .enumerate()
                    .map(|(i, y)| {
                        [
                            i as f32 * 1.5,
                            8. - (y - 0.5 * (lo + hi)) * 12. / (hi - lo).max(0.001),
                        ]
                    })
                    .collect::<Vec<_>>(),
                1.25,
                if is_sel { t.accent } else { t.muted },
            );

            let pick_tid = tid.clone();
            tlist = tlist.child(
                row()
                    .key(format!("tr-row-{}", tid.0))
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .radius(4.0)
                    .center_y()
                    .justify_between()
                    .fill(if is_sel {
                        t.overlay
                    } else {
                        Color::TRANSPARENT
                    })
                    .hover_fill(if is_sel { t.overlay } else { t.hover_bg() })
                    .on_press(move |s: &mut StudioState| {
                        s.selected_track = Some(pick_tid.clone());
                        s.selected_key = Some(0);
                        if s.drawer_mode == AnimDrawerMode::Signals {
                            signal_editor::open_track(s, &pick_tid);
                        } else if s.drawer_mode == AnimDrawerMode::Collapsed {
                            s.drawer_mode = AnimDrawerMode::Curve;
                        }
                    })
                    .child(
                        row()
                            .key("tr-left")
                            .center_y()
                            .gap(6.0)
                            .child(el().size(5.0, 5.0).radius(2.5).fill(if is_sel {
                                t.accent
                            } else {
                                t.muted
                            }))
                            .child(
                                text(format_pass_subtitle(&tid.0, 10))
                                    .font(TS_LABEL)
                                    .color(if is_sel { t.text } else { t.subtext }),
                            ),
                    )
                    .child(
                        row()
                            .key("tr-right")
                            .child(el().size(48., 16.).shape(preview))
                            .center_y()
                            .gap(6.0)
                            .child(
                                text(format!("{val_now:.2}"))
                                    .font(TS_MICRO)
                                    .color(if is_sel { t.accent } else { t.subtext }),
                            )
                            .child(text(kind_str).font(TS_MICRO).color(t.muted)),
                    ),
            );
        }

        panel = panel
            .child(h_divider(t))
            .child(
                row()
                    .key("tr-header")
                    .w_full()
                    .px(6.0)
                    .center_y()
                    .justify_between()
                    .child(text("TRACKS").font(TS_SECTION).color(t.muted))
                    .child(if s.graph.signals.is_some() {
                        ghost_pill(
                            t,
                            "tracks-fx",
                            "Signals",
                            s.drawer_mode == AnimDrawerMode::Signals,
                            signal_editor::open,
                        )
                    } else {
                        el()
                    })
                    .child(
                        text(format!("{}", s.graph.tracks.len()))
                            .font(TS_MICRO)
                            .color(t.subtext),
                    ),
            )
            .child(tlist);
    }

    panel
}

fn viewport_panel(s: &StudioState) -> El {
    let t = &s.theme;
    col()
        .key("viewport-panel")
        .grow(1.0)
        .h_full()
        .min_h(0.0)
        .padding(if s.focus_mode { 0. } else { 10. })
        .fill(t.bg)
        .child(
            rune::effect(VIEWPORT_SLOT)
                .key("viewport-effect")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .radius(0.0),
        )
}

fn inspector_panel(s: &StudioState) -> El {
    let t = &s.theme;
    let mut body = col()
        .key("inspector-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(12.0)
        .scroll(ScrollSpec::default());

    let node_id = s.selected_node.clone();
    if let Some(node) = s.graph.node(&node_id) {
        match &node.kind {
            NodeKind::Shader { path, inputs, .. } => {
                body = body.child(kv_section(t, "SOURCE", path));
                if !inputs.is_empty() {
                    let wires = inputs
                        .iter()
                        .map(|(k, v)| format!("{k} ← {v}"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    body = body.child(kv_section(t, "SOCKETS", &wires));
                }

                if let Some(refl) = s.reflected.get(&node_id)
                    && let Some(block) = &refl.uniform_block
                {
                    let mut user_fields = col().key("uniform-fields").w_full().gap(12.0);
                    let mut builtin_rows = col().key("builtin-rows").w_full().gap(4.0);
                    let mut has_user = false;
                    let mut has_builtin = false;

                    for field in &block.fields {
                        let is_builtin =
                            matches!(field.name.as_str(), "time" | "frame" | "resolution");
                        if is_builtin {
                            has_builtin = true;
                            let val_str = match field.name.as_str() {
                                "time" => format!("{:.3}s", s.current_sample().seconds()),
                                "frame" => format!("{}", s.frame),
                                "resolution" => {
                                    format!("{}×{}", s.graph.scene.width, s.graph.scene.height)
                                }
                                _ => "-".to_string(),
                            };
                            builtin_rows = builtin_rows.child(
                                row()
                                    .key(format!("b-{}", field.name))
                                    .w_full()
                                    .center_y()
                                    .justify_between()
                                    .child(text(field.name.clone()).font(TS_MICRO).color(t.muted))
                                    .child(text(val_str).font(TS_MICRO).color(t.subtext)),
                            );
                            continue;
                        }

                        has_user = true;
                        user_fields = user_fields.child(scalar_param_control(
                            s,
                            &node_id,
                            NodeParamTarget::Shader(field.name.clone()),
                            &field.name,
                            &format!("{} · +{}B", field.ty, field.offset),
                            &format!("uf-{}", field.name),
                        ));
                    }

                    if has_user {
                        body = body
                            .child(h_divider(t))
                            .child(
                                row()
                                    .key("u-hdr")
                                    .w_full()
                                    .justify_between()
                                    .child(text("UNIFORMS").font(TS_SECTION).color(t.muted))
                                    .child(
                                        text(format!(
                                            "{} B · @binding({})",
                                            block.total_size, block.binding
                                        ))
                                        .font(TS_MICRO)
                                        .color(t.muted),
                                    ),
                            )
                            .child(user_fields);
                    }

                    if has_builtin {
                        body = body
                            .child(h_divider(t))
                            .child(text("BUILTINS").font(TS_SECTION).color(t.muted))
                            .child(builtin_rows);
                    }
                }
            }
            NodeKind::Composite { base, layers } => {
                let pick_base = base.clone();
                body = body
                    .child(text("BASE PASS").font(TS_SECTION).color(t.muted))
                    .child(
                        row()
                            .key("comp-base")
                            .w_full()
                            .px(8.0)
                            .py(5.0)
                            .radius(6.0)
                            .center_y()
                            .justify_between()
                            .fill(t.elevated)
                            .hover_fill(t.overlay)
                            .border(1.0, t.hairline())
                            .on_press(move |s: &mut StudioState| {
                                s.selected_node = pick_base.clone();
                            })
                            .child(text(base.0.clone()).font(TS_DETAIL).color(t.text))
                            .child(text("select →").font(TS_MICRO).color(t.muted)),
                    );

                if !layers.is_empty() {
                    let mut layers_col = col().key("comp-layers").w_full().gap(10.0);
                    for (idx, layer) in layers.iter().enumerate() {
                        let pick_src = layer.source.clone();
                        let blend_nid = node_id.clone();
                        layers_col = layers_col.child(
                            col()
                                .key(format!("comp-l-{idx}"))
                                .w_full()
                                .gap(6.0)
                                .child(
                                    row()
                                        .key("cl-hdr")
                                        .w_full()
                                        .center_y()
                                        .justify_between()
                                        .child(
                                            row()
                                                .key("cl-src")
                                                .px(6.0)
                                                .py(2.0)
                                                .radius(5.0)
                                                .hover_fill(t.hover_bg())
                                                .on_press(move |s: &mut StudioState| {
                                                    s.selected_node = pick_src.clone();
                                                })
                                                .child(
                                                    text(format!("L{idx} · {}", layer.source))
                                                        .font(TS_DETAIL)
                                                        .color(t.text),
                                                ),
                                        )
                                        .child(
                                            el().key("cl-blend")
                                                .px(7.0)
                                                .py(2.0)
                                                .radius(5.0)
                                                .fill(t.elevated)
                                                .hover_fill(t.overlay)
                                                .border(1.0, t.hairline())
                                                .on_press(move |s: &mut StudioState| {
                                                    s.cycle_composite_blend(&blend_nid, idx);
                                                })
                                                .child(
                                                    text(layer.blend.to_string())
                                                        .font(TS_MICRO)
                                                        .color(t.accent),
                                                ),
                                        ),
                                )
                                .child(scalar_param_control(
                                    s,
                                    &node_id,
                                    NodeParamTarget::CompositeOpacity(idx),
                                    "opacity",
                                    "blend weight",
                                    &format!("comp-{idx}-op"),
                                )),
                        );
                    }
                    body = body
                        .child(h_divider(t))
                        .child(text("LAYERS").font(TS_SECTION).color(t.muted))
                        .child(layers_col);
                }
            }
            NodeKind::Text {
                content,
                align,
                font,
                ..
            } => {
                body = body
                    .child(kv_section(t, "TEXT CONTENT", content))
                    .child(
                        row()
                            .key("txt-font-row")
                            .w_full()
                            .center_y()
                            .justify_between()
                            .child(text("FONT").font(TS_SECTION).color(t.muted))
                            .child(
                                text(font.as_deref().unwrap_or("DejaVuSans").to_string())
                                    .font(TS_MICRO)
                                    .color(t.subtext),
                            ),
                    )
                    .child(h_divider(t))
                    .child(align_selector(t, &node_id, *align))
                    .child(h_divider(t))
                    .child(text("PARAMETERS").font(TS_SECTION).color(t.muted))
                    .child(
                        col()
                            .key("txt-params")
                            .w_full()
                            .gap(12.0)
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TextSize,
                                "size",
                                "px · float",
                                "txt-size",
                            ))
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TextOpacity,
                                "opacity",
                                "float",
                                "txt-op",
                            ))
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TextReveal,
                                "reveal",
                                "typewriter · float",
                                "txt-rev",
                            )),
                    );
            }
            NodeKind::Typst {
                source, ppi, align, ..
            } => {
                body = body
                    .child(kv_section(t, "TYPST MARKUP", source))
                    .child(
                        row()
                            .key("typ-ppi-row")
                            .w_full()
                            .center_y()
                            .justify_between()
                            .child(text("RASTER PPI").font(TS_SECTION).color(t.muted))
                            .child(
                                text(format!("{ppi:.0} ppi"))
                                    .font(TS_MICRO)
                                    .color(t.subtext),
                            ),
                    )
                    .child(h_divider(t))
                    .child(align_selector(t, &node_id, *align))
                    .child(h_divider(t))
                    .child(text("PARAMETERS").font(TS_SECTION).color(t.muted))
                    .child(
                        col()
                            .key("typ-params")
                            .w_full()
                            .gap(12.0)
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TypstScale,
                                "scale",
                                "float",
                                "typ-scale",
                            ))
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TypstOpacity,
                                "opacity",
                                "float",
                                "typ-op",
                            ))
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::TypstReveal,
                                "reveal",
                                "wipe · float",
                                "typ-rev",
                            )),
                    );
            }
            NodeKind::Overlay { path, .. } => {
                body = body
                    .child(kv_section(t, "OVERLAY IMAGE", path))
                    .child(h_divider(t))
                    .child(text("PARAMETERS").font(TS_SECTION).color(t.muted))
                    .child(
                        col()
                            .key("ov-params")
                            .w_full()
                            .gap(12.0)
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::OverlayScale,
                                "scale",
                                "float",
                                "ov-scale",
                            ))
                            .child(scalar_param_control(
                                s,
                                &node_id,
                                NodeParamTarget::OverlayOpacity,
                                "opacity",
                                "float",
                                "ov-op",
                            )),
                    );
            }
            NodeKind::Feedback { source, init } => {
                let init_str = init
                    .as_ref()
                    .map_or_else(|| "none (clear)".to_string(), |n| n.0.clone());
                body = body.child(kv_section(
                    t,
                    "FEEDBACK",
                    &format!("source(t-1): {source}\ninit: {init_str}"),
                ));
            }
            NodeKind::Switch {
                selector,
                cases,
                default,
            } => {
                let active_idx = s.resolved_switch_index(&node_id);
                let val_now =
                    selector.eval_with_tracks(s.current_sample().seconds(), &s.graph.tracks);
                body = body.child(kv_section(
                    t,
                    "SWITCH SELECTOR",
                    &format!(
                        "mode: {}\neval: {val_now}\ndefault: {default}",
                        s.graph.scene.mode
                    ),
                ));

                let mut branch_col = col().key("sw-branches").w_full().gap(4.0);
                let auto_nid = node_id.clone();
                let is_auto = s
                    .switch_overrides
                    .get(&node_id)
                    .copied()
                    .flatten()
                    .is_none();
                branch_col = branch_col.child(switch_branch_btn(
                    t,
                    "sw-auto",
                    "Auto (Timeline selector)",
                    is_auto,
                    move |s| s.set_switch_override(&auto_nid, None),
                ));

                for (idx, case_id) in cases.iter().enumerate() {
                    let nid = node_id.clone();
                    let is_active = active_idx == Some(idx);
                    branch_col = branch_col.child(switch_branch_btn(
                        t,
                        &format!("sw-case-{idx}"),
                        &format!("{idx}: {case_id}"),
                        is_active,
                        move |s| s.set_switch_override(&nid, Some(idx)),
                    ));
                }
                body = body
                    .child(h_divider(t))
                    .child(text("BRANCH OVERRIDE").font(TS_SECTION).color(t.muted))
                    .child(branch_col);
            }
        }
    }

    col()
        .key("inspector-panel")
        .w(286.0)
        .h_full()
        .min_h(0.0)
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .fill(t.surface)
        .border_sides([0.0, 0.0, 0.0, 1.0], t.hairline())
        .child(
            row()
                .key("insp-header")
                .w_full()
                .center_y()
                .justify_between()
                .child(text("INSPECTOR").font(TS_SECTION).color(t.muted))
                .child(
                    text(s.selected_node.0.clone())
                        .font(TS_DETAIL)
                        .color(t.text),
                ),
        )
        .child(body)
}

fn scalar_param_control(
    s: &StudioState,
    node_id: &NodeId,
    target: NodeParamTarget,
    label: &str,
    subtitle: &str,
    key_prefix: &str,
) -> El {
    let t = &s.theme;
    let value_info = s.effective_node_param(node_id, &target);
    let (value_str, is_anim, cur_val) = match value_info {
        Some((val, anim)) => (format_param_value(&val), anim, Some(val)),
        None => ("-".to_string(), false, None),
    };
    let anim_state = s.node_param_anim_state(node_id, &target);
    let generated = anim_state
        .as_ref()
        .and_then(|a| a.3.as_ref())
        .and_then(|id| signal_editor::output(s, id))
        .is_some();
    let range = if generated {
        None
    } else {
        s.node_param_range(node_id, &target)
    };

    let mut name_row = row().key("p-name").center_y().gap(5.0);
    if let Some((is_track, on_key, is_sampled, _)) = &anim_state {
        let n_kf = node_id.clone();
        let t_kf = target.clone();
        name_row = name_row.child(keyframe_toggle_btn(
            t,
            &format!("{key_prefix}-kf"),
            *is_track,
            *on_key,
            *is_sampled,
            move |s: &mut StudioState| s.toggle_node_param_keyframe(&n_kf, &t_kf),
        ));
    }
    name_row = name_row.child(text(label.to_string()).font(TS_LABEL).color(t.text));

    let mut right_row = row().key("p-right").center_y().gap(4.0).child(
        text(value_str)
            .font(TS_DETAIL)
            .color(if is_anim { t.accent } else { t.subtext }),
    );
    let can_step = cur_val
        .as_ref()
        .is_some_and(|v| v.as_f32().is_some() || matches!(v, ParamValue::Bool(_)));
    if can_step && !generated {
        let n_dec = node_id.clone();
        let t_dec = target.clone();
        let n_inc = node_id.clone();
        let t_inc = target.clone();
        right_row = right_row
            .child(mini_step(t, "dec", "−", move |s| {
                s.adjust_node_param(&n_dec, &t_dec, -1.0);
            }))
            .child(mini_step(t, "inc", "+", move |s| {
                s.adjust_node_param(&n_inc, &t_inc, 1.0);
            }));
    }

    let mut field_col = col().key(key_prefix.to_string()).w_full().gap(5.0).child(
        row()
            .key("p-top")
            .w_full()
            .center_y()
            .justify_between()
            .child(name_row)
            .child(right_row),
    );

    if let (Some((lo, hi)), Some(val)) = (range, cur_val) {
        let frac = scalar_frac(&val, lo, hi);
        let n_drag = node_id.clone();
        let t_drag = target;
        field_col = field_col.child(continuous_slider_phase(
            t,
            &format!("{key_prefix}-sl"),
            frac,
            move |s: &mut StudioState, f: f32, phase: Phase| {
                s.set_node_param_normalized_drag(&n_drag, &t_drag, f, phase);
            },
        ));
    }

    let mut meta_row = row()
        .key("p-meta")
        .w_full()
        .justify_between()
        .center_y()
        .child(text(subtitle.to_string()).font(TS_MICRO).color(t.muted));

    if let Some((_, _, _, Some(tid))) = anim_state {
        let open_tid = tid.clone();
        meta_row = meta_row.child(
            el().key(format!("{key_prefix}-tr-{}", tid.0))
                .px(5.0)
                .py(1.0)
                .radius(4.0)
                .fill(t.accent.alpha(0.12))
                .hover_fill(t.accent.alpha(0.22))
                .on_press(move |s: &mut StudioState| {
                    signal_editor::open_track(s, &open_tid);
                })
                .child(text(format!("@{}", tid.0)).font(TS_MICRO).color(t.accent)),
        );
    } else if let Some((lo, hi)) = range {
        meta_row = meta_row.child(
            text(format!(
                "{}..{}",
                format_compact_f32(lo),
                format_compact_f32(hi)
            ))
            .font(TS_MICRO)
            .color(t.muted),
        );
    }

    field_col.child(meta_row)
}

fn align_selector(t: &StudioTheme, node_id: &NodeId, current: TextAlign) -> El {
    let nid_l = node_id.clone();
    let nid_c = node_id.clone();
    let nid_r = node_id.clone();
    row()
        .key("align-row")
        .w_full()
        .center_y()
        .justify_between()
        .child(text("ALIGN").font(TS_SECTION).color(t.muted))
        .child(
            row()
                .key("align-pills")
                .center_y()
                .gap(4.0)
                .child(handle_pill(
                    t,
                    "al-left",
                    "Left",
                    current == TextAlign::Left,
                    move |s| s.set_node_align(&nid_l, TextAlign::Left),
                ))
                .child(handle_pill(
                    t,
                    "al-center",
                    "Center",
                    current == TextAlign::Center,
                    move |s| s.set_node_align(&nid_c, TextAlign::Center),
                ))
                .child(handle_pill(
                    t,
                    "al-right",
                    "Right",
                    current == TextAlign::Right,
                    move |s| s.set_node_align(&nid_r, TextAlign::Right),
                )),
        )
}

fn keyframe_toggle_btn(
    t: &StudioTheme,
    key: &str,
    is_track: bool,
    on_key: bool,
    is_sampled: bool,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    let mut shape = Shape::new().view_box(12.0, 12.0);
    if is_sampled {
        shape = shape.stroke(
            [[1.5, 8.5], [4.0, 3.0], [6.5, 9.0], [9.0, 3.5], [10.5, 6.0]],
            1.4,
            t.accent,
        );
    } else {
        let pts = [[6.0, 2.0], [10.0, 6.0], [6.0, 10.0], [2.0, 6.0]];
        if on_key {
            shape = shape.fill(pts, t.accent);
        } else if is_track {
            shape = shape.fill(pts, t.accent.alpha(0.35)).stroke_with(
                pts,
                true,
                1.3,
                LineCap::Round,
                t.accent,
            );
        } else {
            shape = shape.stroke_with(pts, true, 1.2, LineCap::Round, t.muted);
        }
    }

    row()
        .key(key.to_string())
        .size(16.0, 16.0)
        .radius(4.0)
        .items_center()
        .justify_center()
        .hover_fill(t.hover_bg())
        .on_press(on_click)
        .child(el().size(12.0, 12.0).shape(shape))
}

fn switch_branch_btn(
    t: &StudioTheme,
    key: &str,
    label: &str,
    active: bool,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    row()
        .key(key.to_string())
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(6.0)
        .center_y()
        .justify_between()
        .fill(if active {
            t.accent.alpha(0.14)
        } else {
            t.elevated
        })
        .hover_fill(if active {
            t.accent.alpha(0.22)
        } else {
            t.overlay
        })
        .border(
            1.0,
            if active {
                t.accent.alpha(0.45)
            } else {
                t.hairline()
            },
        )
        .on_press(on_click)
        .child(text(label.to_string()).font(TS_MICRO).color(if active {
            t.accent
        } else {
            t.subtext
        }))
}

fn animation_drawer(s: &StudioState) -> El {
    let t = &s.theme;
    let mode = s.drawer_mode;
    let wire_count: usize = s
        .graph
        .nodes
        .iter()
        .map(|n| Graph::all_referenced_nodes(n).len())
        .sum();

    let mut tabs = row()
        .key("drawer-tabs")
        .center_y()
        .gap(4.0)
        .child(ghost_pill(
            t,
            "tab-graph",
            "Graph",
            mode == AnimDrawerMode::Graph,
            |s| s.drawer_mode = AnimDrawerMode::Graph,
        ))
        .child(ghost_pill(
            t,
            "tab-dopesheet",
            "Dopesheet",
            mode == AnimDrawerMode::Dopesheet,
            |s| s.drawer_mode = AnimDrawerMode::Dopesheet,
        ))
        .child(ghost_pill(
            t,
            "tab-curve",
            "F-Curve",
            mode == AnimDrawerMode::Curve,
            |s| s.drawer_mode = AnimDrawerMode::Curve,
        ));

    if s.graph.signals.is_some() {
        tabs = tabs.child(ghost_pill(
            t,
            "tab-signals",
            "Signals",
            mode == AnimDrawerMode::Signals,
            signal_editor::open,
        ));
    }
    if mode == AnimDrawerMode::Signals {
        if let Some(p) = &s.graph.signals {
            tabs = tabs.child(
                text(format!("· {} ops · {} Hz", p.ops.len(), p.hz))
                    .font(TS_MICRO)
                    .color(t.subtext),
            );
        }
    } else if mode == AnimDrawerMode::Graph {
        tabs = tabs.child(
            text(format!(
                "· {} nodes · {wire_count} wires",
                s.graph.nodes.len()
            ))
            .font(TS_MICRO)
            .color(t.subtext),
        );
    } else {
        tabs = tabs.child(s.selected_track.as_ref().map_or_else(
            || text("no track").font(TS_MICRO).color(t.muted),
            |tid| text(format!("· {}", tid.0)).font(TS_MICRO).color(t.accent),
        ));
    }

    let mut header = row()
        .key("drawer-header")
        .w_full()
        .h(38.0)
        .px(14.0)
        .center_y()
        .justify_between()
        .fill(t.surface)
        .border_sides([1.0, 0.0, 1.0, 0.0], t.hairline())
        .child(tabs);

    let mut right_tools = row().key("drawer-tools").center_y().gap(4.0);
    if mode == AnimDrawerMode::Signals {
        if let Some(id) = &s.selected_track
            && signal_editor::output(s, id).is_some()
        {
            right_tools = right_tools.child(handle_pill(
                t,
                "signal-root",
                &format!("Output · {}", format_pass_subtitle(id.as_str(), 22)),
                false,
                signal_editor::open,
            ));
        }
    } else if mode == AnimDrawerMode::Graph {
        right_tools = right_tools.child(handle_pill(t, "graph-reset", "Auto Layout", false, |s| {
            s.reset_graph_layout();
        }));
    } else if mode == AnimDrawerMode::Curve
        && let Some(track) = s.selected_track_ref()
    {
        match &track.kind {
            TrackKind::Curve(curve) => {
                if let Some(kidx) = s.selected_key
                    && let Some(key) = curve.keys.get(kidx)
                {
                    right_tools = right_tools
                        .child(
                            text(format!("k{kidx} {:.2}s → {:.3}", key.time, key.value))
                                .font(TS_MICRO)
                                .color(t.subtext),
                        )
                        .child(v_divider(t, 10.0))
                        .child(handle_pill(
                            t,
                            "hm-auto",
                            "Auto",
                            key.handle_mode == HandleMode::Auto,
                            |s| s.set_selected_key_handle_mode(HandleMode::Auto),
                        ))
                        .child(handle_pill(
                            t,
                            "hm-vec",
                            "Vec",
                            key.handle_mode == HandleMode::Vector,
                            |s| s.set_selected_key_handle_mode(HandleMode::Vector),
                        ))
                        .child(handle_pill(
                            t,
                            "hm-align",
                            "Align",
                            key.handle_mode == HandleMode::Aligned,
                            |s| s.set_selected_key_handle_mode(HandleMode::Aligned),
                        ))
                        .child(handle_pill(
                            t,
                            "hm-free",
                            "Free",
                            key.handle_mode == HandleMode::Free,
                            |s| s.set_selected_key_handle_mode(HandleMode::Free),
                        ))
                        .child(v_divider(t, 10.0))
                        .child(handle_pill(
                            t,
                            "ip-bez",
                            "Bez",
                            key.interp == Interp::Bezier,
                            |s| s.set_selected_key_interp(Interp::Bezier),
                        ))
                        .child(handle_pill(
                            t,
                            "ip-lin",
                            "Lin",
                            key.interp == Interp::Linear,
                            |s| s.set_selected_key_interp(Interp::Linear),
                        ))
                        .child(handle_pill(
                            t,
                            "ip-hold",
                            "Hold",
                            key.interp == Interp::Hold,
                            |s| s.set_selected_key_interp(Interp::Hold),
                        ))
                        .child(v_divider(t, 10.0));
                }
                right_tools = right_tools
                    .child(handle_pill(t, "kf-add", "+Key", false, |s| {
                        s.add_key_at_playhead();
                    }))
                    .child(handle_pill(t, "kf-del", "Del", false, |s| {
                        s.delete_selected_key();
                    }));
            }
            TrackKind::Sampled(sampled) => {
                right_tools = right_tools.child(
                    text(if let Some(value) = s.live.values.get(&track.id) {
                        format!("LIVE · {value:.4} · {:.0} Hz", sampled.fps)
                    } else {
                        format!(
                            "Signal · {} samples @ {:.0}Hz (read-only)",
                            sampled.values.len(),
                            sampled.fps
                        )
                    })
                    .font(TS_MICRO)
                    .color(t.muted),
                );
            }
        }
    }

    right_tools = right_tools.child(ghost_pill(t, "drawer-close", "×", false, |s| {
        s.drawer_mode = AnimDrawerMode::Collapsed;
    }));
    header = header.child(right_tools);

    let body = match mode {
        AnimDrawerMode::Graph => graph_editor_view(s),
        AnimDrawerMode::Signals => signal_editor::view(s),
        AnimDrawerMode::Dopesheet => dopesheet_view(s),
        AnimDrawerMode::Curve => curve_editor_view(s),
        AnimDrawerMode::Collapsed => el(),
    };

    col()
        .key("animation-drawer")
        .w_full()
        .h(232.0)
        .min_h(0.0)
        .fill(t.surface)
        .child(header)
        .child(body)
}

fn graph_editor_view(s: &StudioState) -> El {
    let t = &s.theme;
    if s.graph.nodes.is_empty() {
        return row()
            .key("graph-empty")
            .w_full()
            .grow(1.0)
            .items_center()
            .justify_center()
            .child(
                text("No render pass nodes in graph.")
                    .font(TS_MICRO)
                    .color(t.muted),
            );
    }

    let mut max_x = 800.0_f32;
    let mut max_y = 176.0_f32;
    for node in &s.graph.nodes {
        let p = s
            .node_positions
            .get(&node.id)
            .copied()
            .unwrap_or([22.0, 22.0]);
        max_x = max_x.max(p[0] + GRAPH_CARD_W + 40.0);
        max_y = max_y.max(p[1] + GRAPH_CARD_H + 34.0);
        if let NodeKind::Feedback { source, .. } = &node.kind {
            let sp = s
                .node_positions
                .get(source)
                .copied()
                .unwrap_or([22.0, 22.0]);
            max_y = max_y.max(sp[1].max(p[1]) + GRAPH_CARD_H + 34.0);
        }
    }
    let board_w = max_x.max(1220.0);
    let board_h = max_y.max(198.0);

    let pass_map: HashMap<&NodeId, usize> = s
        .compiled
        .passes
        .iter()
        .map(|p| (&p.id, p.pass_index))
        .collect();
    let active_view_id = s.inspect_node.as_ref().unwrap_or(&s.graph.output);

    let mut wire_shape = Shape::new();
    // Subtle Obsidian dot grid spaced 28px apart in 1:1 logical coordinates.
    let mut gx = 14.0_f32;
    while gx < board_w {
        let mut gy = 14.0_f32;
        while gy < board_h {
            wire_shape = wire_shape.rect([gx, gy, 1.5, 1.5], t.text.alpha(0.055));
            gy += 28.0;
        }
        gx += 28.0;
    }

    let mut has_in: HashSet<&NodeId> = HashSet::new();
    let mut has_out: HashSet<&NodeId> = HashSet::new();

    for dst in &s.graph.nodes {
        let dst_pos = s
            .node_positions
            .get(&dst.id)
            .copied()
            .unwrap_or([22.0, 22.0]);
        let dst_pt = [dst_pos[0], dst_pos[1] + GRAPH_CARD_H * 0.5];

        let active_switch_dep = if let NodeKind::Switch { cases, default, .. } = &dst.kind {
            Some(
                s.resolved_switch_index(&dst.id)
                    .and_then(|idx| cases.get(idx))
                    .unwrap_or(default),
            )
        } else {
            None
        };

        for dep_id in Graph::node_dependencies(dst) {
            has_in.insert(&dst.id);
            has_out.insert(dep_id);
            let src_pos = s
                .node_positions
                .get(dep_id)
                .copied()
                .unwrap_or([22.0, 22.0]);
            let src_pt = [src_pos[0] + GRAPH_CARD_W, src_pos[1] + GRAPH_CARD_H * 0.5];

            let (width, col, dashed) = if let Some(active_dep) = active_switch_dep {
                if dep_id == active_dep {
                    (2.0, t.accent.alpha(0.84), false)
                } else {
                    (1.2, t.muted.alpha(0.36), true)
                }
            } else if dep_id == &s.selected_node || dst.id == s.selected_node {
                (2.0, t.accent.alpha(0.88), false)
            } else if pass_map.contains_key(dep_id) && pass_map.contains_key(&dst.id) {
                (1.5, t.subtext.alpha(0.42), false)
            } else {
                (1.2, t.muted.alpha(0.30), true)
            };

            wire_shape = add_cubic_wire(wire_shape, src_pt, dst_pt, width, col, dashed);
        }

        if let NodeKind::Feedback { source, .. } = &dst.kind {
            has_in.insert(&dst.id);
            has_out.insert(source);
            let src_pos = s
                .node_positions
                .get(source)
                .copied()
                .unwrap_or([22.0, 22.0]);
            let src_pt = [src_pos[0] + GRAPH_CARD_W, src_pos[1] + GRAPH_CARD_H * 0.5];
            let loop_y = src_pos[1].max(dst_pos[1]) + GRAPH_CARD_H + 20.0;
            let fb_col = t.danger.mix(t.accent, 0.35).alpha(0.78);
            wire_shape = add_feedback_arc(wire_shape, src_pt, dst_pt, loop_y, 1.5, fb_col);
        }
    }

    for node in &s.graph.nodes {
        let pos = s
            .node_positions
            .get(&node.id)
            .copied()
            .unwrap_or([22.0, 22.0]);
        let mid_y = pos[1] + GRAPH_CARD_H * 0.5;
        let is_hi = node.id == s.selected_node || &node.id == active_view_id;
        let sock_col = if is_hi {
            t.accent
        } else {
            t.subtext.alpha(0.65)
        };
        if has_in.contains(&node.id) {
            wire_shape =
                wire_shape.rounded_rect([pos[0] - 3.0, mid_y - 3.0, 6.0, 6.0], 3.0, sock_col);
        }
        if has_out.contains(&node.id) {
            wire_shape = wire_shape.rounded_rect(
                [pos[0] + GRAPH_CARD_W - 3.0, mid_y - 3.0, 6.0, 6.0],
                3.0,
                sock_col,
            );
        }
    }

    let mut board = el()
        .key("graph-board")
        .w(board_w)
        .h(board_h)
        .shape(wire_shape);

    for node in &s.graph.nodes {
        let node_id = node.id.clone();
        let pos = s
            .node_positions
            .get(&node_id)
            .copied()
            .unwrap_or([22.0, 22.0]);
        let is_selected = node_id == s.selected_node;
        let is_viewed = &node_id == active_view_id;
        let pass_idx = pass_map.get(&node_id).copied();

        let kind_tag = match &node.kind {
            NodeKind::Shader { .. } => "wgsl",
            NodeKind::Composite { .. } => "comp",
            NodeKind::Text { .. } => "text",
            NodeKind::Typst { .. } => "typ",
            NodeKind::Overlay { .. } => "img",
            NodeKind::Feedback { .. } => "feed",
            NodeKind::Switch { .. } => "sw",
        };
        let sub_label = match &node.kind {
            NodeKind::Switch { cases, default, .. } => {
                let branch = s
                    .resolved_switch_index(&node_id)
                    .and_then(|idx| cases.get(idx))
                    .unwrap_or(default);
                format!("-> {}", format_pass_subtitle(&branch.0, 9))
            }
            _ => match pass_idx {
                Some(idx) => format!("p{idx}"),
                None => "pruned".to_string(),
            },
        };

        let drag_id = node_id.clone();
        let view_id = node_id.clone();
        let dot_col = if is_viewed {
            t.accent
        } else if pass_idx.is_some() {
            t.text.alpha(0.26)
        } else {
            t.muted.alpha(0.32)
        };
        let border_col = if is_selected {
            t.accent.alpha(0.85)
        } else if is_viewed {
            t.accent.alpha(0.42)
        } else {
            t.border()
        };

        let card = col()
            .key(format!("gnode-{}", node_id.0))
            .absolute(pos[0], pos[1])
            .size(GRAPH_CARD_W, GRAPH_CARD_H)
            .px(7.0)
            .py(5.0)
            .gap(2.0)
            .radius(5.0)
            .fill(if is_selected { t.overlay } else { t.surface })
            .hover_fill(if is_selected { t.overlay } else { t.elevated })
            .border(1.0, border_col)
            .on_drag(move |s: &mut StudioState, d: &mut Drag, _| {
                s.drag_graph_node(&drag_id, d.phase, d.cancelled(), d.dx, d.dy, d.clicks);
            })
            .child(
                row()
                    .key("gn-top")
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(
                        row()
                            .key("gn-id")
                            .center_y()
                            .gap(5.0)
                            .child(el().size(5.0, 5.0).radius(2.5).fill(dot_col))
                            .child(
                                text(format_pass_subtitle(&node_id.0, 10))
                                    .font(TS_LABEL)
                                    .color(if is_selected { t.text } else { t.subtext }),
                            ),
                    )
                    .child(text(kind_tag).font(TS_MICRO).color(t.muted)),
            )
            .child(
                row()
                    .key("gn-bot")
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(text(sub_label).font(TS_MICRO).color(t.muted))
                    .child(
                        el().key("gn-view")
                            .px(5.0)
                            .py(1.0)
                            .radius(4.0)
                            .fill(if is_viewed {
                                t.accent.alpha(0.14)
                            } else {
                                Color::TRANSPARENT
                            })
                            .hover_fill(t.hover_bg())
                            .on_press(move |s: &mut StudioState| {
                                if s.inspect_node.as_ref() == Some(&view_id)
                                    || view_id == s.graph.output
                                {
                                    s.set_inspect_node(None);
                                } else {
                                    s.set_inspect_node(Some(view_id.clone()));
                                }
                            })
                            .child(
                                text(if is_viewed { "live" } else { "view" })
                                    .font(TS_MICRO)
                                    .color(if is_viewed { t.accent } else { t.muted }),
                            ),
                    ),
            );

        board = board.child(card);
    }

    row()
        .key("graph-drawer-wrap")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(14.0)
        .py(8.0)
        .child(
            col()
                .key("graph-scroll")
                .w_full()
                .h_full()
                .min_h(0.0)
                .radius(4.0)
                .fill(t.bg)
                .border(1.0, t.hairline())
                .scroll_xy()
                .child(board),
        )
}

fn add_cubic_wire(
    shape: Shape,
    p0: [f32; 2],
    p3: [f32; 2],
    width: f32,
    col: Color,
    dashed: bool,
) -> Shape {
    let dx = ((p3[0] - p0[0]).abs() * 0.45).clamp(28.0, 96.0);
    let p1 = [p0[0] + dx, p0[1]];
    let p2 = [p3[0] - dx, p3[1]];
    sample_bezier_stroke(shape, p0, p1, p2, p3, 22, width, col, dashed)
}

fn add_feedback_arc(
    shape: Shape,
    p0: [f32; 2],
    p3: [f32; 2],
    loop_y: f32,
    width: f32,
    col: Color,
) -> Shape {
    let p1 = [p0[0] + 42.0, loop_y];
    let p2 = [p3[0] - 42.0, loop_y];
    sample_bezier_stroke(shape, p0, p1, p2, p3, 26, width, col, true)
}

#[allow(clippy::too_many_arguments)]
fn sample_bezier_stroke(
    mut shape: Shape,
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    steps: usize,
    width: f32,
    col: Color,
    dashed: bool,
) -> Shape {
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = i as f32 / steps as f32;
        let inv = 1.0 - u;
        let w0 = inv * inv * inv;
        let w1 = 3.0 * inv * inv * u;
        let w2 = 3.0 * inv * u * u;
        let w3 = u * u * u;
        pts.push([
            w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
            w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
        ]);
    }
    if dashed {
        for i in 0..steps {
            if i % 3 != 2 {
                shape = shape.line(pts[i], pts[i + 1], width, LineCap::Round, col);
            }
        }
        shape
    } else {
        shape.stroke(pts, width, col)
    }
}

fn handle_pill(
    t: &StudioTheme,
    key: &str,
    label: &str,
    active: bool,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    el().key(key.to_string())
        .px(6.0)
        .py(2.0)
        .radius(5.0)
        .fill(if active {
            t.accent.alpha(0.16)
        } else {
            Color::TRANSPARENT
        })
        .hover_fill(if active {
            t.accent.alpha(0.24)
        } else {
            t.hover_bg()
        })
        .on_press(on_click)
        .child(text(label.to_string()).font(TS_MICRO).color(if active {
            t.accent
        } else {
            t.subtext
        }))
}

fn dopesheet_view(s: &StudioState) -> El {
    let t = &s.theme;
    if s.graph.tracks.is_empty() && s.audio.waveform_peaks.is_empty() {
        return row()
            .key("dope-empty")
            .w_full()
            .grow(1.0)
            .items_center()
            .justify_center()
            .child(
                text("No tracks yet — click a ◇ diamond in the Inspector to keyframe a uniform.")
                    .font(TS_MICRO)
                    .color(t.muted),
            );
    }

    let dur = s.graph.scene.duration.max(1e-3);
    let cur_frac = (s.current_sample().seconds() / dur).clamp(0.0, 1.0) as f32;

    let mut rows = col()
        .key("dope-rows")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(4.0)
        .px(14.0)
        .py(8.0)
        .scroll(ScrollSpec::default());

    if !s.audio.waveform_peaks.is_empty() {
        let wave_shape = dopesheet_audio_lane(t, &s.audio.waveform_peaks, cur_frac);
        rows = rows.child(
            row()
                .key("dope-audio-wave")
                .w_full()
                .h(26.0)
                .gap(10.0)
                .center_y()
                .child(
                    row()
                        .key("dope-audio-lbl")
                        .w(156.0)
                        .h_full()
                        .px(8.0)
                        .radius(6.0)
                        .center_y()
                        .justify_between()
                        .fill(t.bg)
                        .border(1.0, t.hairline())
                        .child(text("audio").font(TS_MICRO).color(t.accent))
                        .child(
                            text(format!("{} clip", s.audio.clip_count))
                                .font(TS_MICRO)
                                .color(t.muted),
                        ),
                )
                .child(
                    el().key("lane-audio-wave")
                        .grow(1.0)
                        .h_full()
                        .radius(6.0)
                        .fill(t.bg)
                        .border(1.0, t.hairline())
                        .on_drag(|s: &mut StudioState, d: &mut Drag, _| {
                            if d.phase == Phase::Up && d.cancelled() {
                                return;
                            }
                            let u = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
                            s.set_frame_normalized(u);
                        })
                        .shape(wave_shape),
                ),
        );
    }

    for (tid, track) in &s.graph.tracks {
        let is_sel_track = s.selected_track.as_ref() == Some(tid);
        let pick_tid = tid.clone();
        let lane = match &track.kind {
            TrackKind::Curve(curve) => {
                dopesheet_curve_lane(t, tid, curve, dur, is_sel_track, s.selected_key)
            }
            TrackKind::Sampled(_) => dopesheet_sampled_lane(t, track, dur, is_sel_track),
        };

        rows = rows.child(
            row()
                .key(format!("dope-{}", tid.0))
                .w_full()
                .h(26.0)
                .gap(10.0)
                .center_y()
                .child(
                    row()
                        .key("dope-lbl")
                        .w(156.0)
                        .h_full()
                        .px(8.0)
                        .radius(6.0)
                        .center_y()
                        .justify_between()
                        .fill(if is_sel_track { t.overlay } else { t.bg })
                        .hover_fill(t.hover_bg())
                        .border(
                            1.0,
                            if is_sel_track {
                                t.accent.alpha(0.35)
                            } else {
                                t.hairline()
                            },
                        )
                        .on_press(move |s: &mut StudioState| {
                            s.selected_track = Some(pick_tid.clone());
                            s.drawer_mode = AnimDrawerMode::Curve;
                        })
                        .child(text(tid.0.clone()).font(TS_MICRO).color(if is_sel_track {
                            t.text
                        } else {
                            t.subtext
                        }))
                        .child(
                            text(match &track.kind {
                                TrackKind::Curve(c) => format!("{}k", c.keys.len()),
                                TrackKind::Sampled(_) => "lut".to_string(),
                            })
                            .font(TS_MICRO)
                            .color(t.muted),
                        ),
                )
                .child(lane_with_playhead(t, tid, cur_frac, lane)),
        );
    }

    rows
}

fn dopesheet_audio_lane(t: &StudioTheme, peaks: &[f32], playhead_frac: f32) -> Shape {
    let mut shape = Shape::new().view_box(CURVE_VB_W, 26.0);
    shape = shape.line(
        [0.0, 13.0],
        [CURVE_VB_W, 13.0],
        1.0,
        LineCap::Butt,
        t.text.alpha(0.06),
    );
    let n = peaks.len().max(1);
    for (i, &p) in peaks.iter().enumerate() {
        let u = (i as f32 + 0.5) / n as f32;
        let x = u * CURVE_VB_W;
        let half_h = (p.clamp(0.0, 1.0) * 10.5).max(0.75);
        shape = shape.line(
            [x, 13.0 - half_h],
            [x, 13.0 + half_h],
            (CURVE_VB_W / n as f32 * 0.65).clamp(1.2, 3.0),
            LineCap::Round,
            t.accent.alpha(0.48),
        );
    }
    let px = playhead_frac.clamp(0.0, 1.0) * CURVE_VB_W;
    shape.line([px, 0.0], [px, 26.0], 1.2, LineCap::Butt, t.accent)
}

fn lane_with_playhead(t: &StudioTheme, tid: &TrackId, playhead_frac: f32, content: Shape) -> El {
    let mut ph_shape = content;
    let x = playhead_frac.clamp(0.0, 1.0) * CURVE_VB_W;
    ph_shape = ph_shape.line(
        [x, 0.0],
        [x, 26.0],
        1.2,
        LineCap::Butt,
        t.accent.alpha(0.75),
    );

    let tid_click = tid.clone();
    el().key(format!("lane-{}", tid.0))
        .grow(1.0)
        .h_full()
        .radius(6.0)
        .fill(t.bg)
        .border(1.0, t.hairline())
        .on_drag(move |s: &mut StudioState, d: &mut Drag, _| {
            if d.phase == Phase::Up && d.cancelled() {
                return;
            }
            let u = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
            s.dopesheet_lane_drag(tid_click.clone(), u, d.phase);
        })
        .shape(ph_shape)
}

fn dopesheet_curve_lane(
    t: &StudioTheme,
    _tid: &TrackId,
    curve: &sheaf_graph::FCurve,
    dur: f64,
    is_sel_track: bool,
    selected_key: Option<usize>,
) -> Shape {
    let mut shape = Shape::new().view_box(CURVE_VB_W, 26.0);
    // Subtle center horizontal rail
    shape = shape.line(
        [0.0, 13.0],
        [CURVE_VB_W, 13.0],
        1.0,
        LineCap::Butt,
        t.text.alpha(0.07),
    );
    // Connect span between first & last keyframe
    if curve.keys.len() >= 2 {
        let x0 = ((curve.keys[0].time / dur) as f32).clamp(0.0, 1.0) * CURVE_VB_W;
        let x1 =
            ((curve.keys[curve.keys.len() - 1].time / dur) as f32).clamp(0.0, 1.0) * CURVE_VB_W;
        shape = shape.line(
            [x0, 13.0],
            [x1, 13.0],
            2.0,
            LineCap::Round,
            if is_sel_track {
                t.accent.alpha(0.38)
            } else {
                t.subtext.alpha(0.24)
            },
        );
    }

    for (idx, k) in curve.keys.iter().enumerate() {
        let cx = ((k.time / dur) as f32).clamp(0.0, 1.0) * CURVE_VB_W;
        let cy = 13.0;
        let is_sel = is_sel_track && selected_key == Some(idx);
        let r = if is_sel { 5.2 } else { 4.2 };
        let col = if is_sel {
            t.accent
        } else if k.interp == Interp::Hold {
            t.subtext
        } else {
            t.text.alpha(0.88)
        };
        shape = shape.fill(
            [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]],
            col,
        );
    }
    shape
}

fn dopesheet_sampled_lane(t: &StudioTheme, track: &Track, dur: f64, is_sel_track: bool) -> Shape {
    let mut shape = Shape::new().view_box(CURVE_VB_W, 26.0);
    let (lo, hi) = track.value_bounds(dur);
    let span = (hi - lo).max(1e-4);
    let samples = 128usize;
    let mut pts = Vec::with_capacity(samples);
    for i in 0..samples {
        let u = i as f32 / (samples - 1) as f32;
        let v = track.eval(dur * f64::from(u));
        let y = 22.0 - ((v - lo) / span).clamp(0.0, 1.0) * 18.0;
        pts.push([u * CURVE_VB_W, y]);
    }
    shape = shape.stroke(
        pts,
        1.5,
        if is_sel_track {
            t.accent
        } else {
            t.accent.alpha(0.55)
        },
    );
    shape
}

fn curve_editor_view(s: &StudioState) -> El {
    let t = &s.theme;
    let Some(track) = s.selected_track_ref() else {
        return row()
            .key("curve-empty")
            .w_full()
            .grow(1.0)
            .items_center()
            .justify_center()
            .child(
                text("Select a track from the left sidebar or click a uniform ◇ diamond to edit its F-curve.")
                    .font(TS_MICRO)
                    .color(t.muted),
            );
    };

    let dur = s.graph.scene.duration.max(1e-3);
    let history = s.live.history.get(&track.id);
    let (v_lo, v_hi) = if let Some(h) = history {
        let lo = h.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = h.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let pad = ((hi - lo) * 0.08).max(0.001);
        (lo - pad, hi + pad)
    } else {
        s.track_display_bounds(track)
    };
    let v_mid = 0.5 * (v_lo + v_hi);
    let v_span = (v_hi - v_lo).max(1e-4);

    let to_vb = |time: f64, val: f32| -> [f32; 2] {
        let x = ((time / dur) as f32).clamp(0.0, 1.0) * CURVE_VB_W;
        let y = (1.0 - ((val - v_lo) / v_span).clamp(0.0, 1.0)) * CURVE_VB_H;
        [x, y]
    };

    let mut shape = Shape::new().view_box(CURVE_VB_W, CURVE_VB_H);

    // Subtle Obsidian grid (quarters in time & value).
    for g in 1..4 {
        let gx = CURVE_VB_W * (g as f32 / 4.0);
        let gy = CURVE_VB_H * (g as f32 / 4.0);
        shape = shape
            .line(
                [gx, 0.0],
                [gx, CURVE_VB_H],
                1.0,
                LineCap::Butt,
                t.text.alpha(0.055),
            )
            .line(
                [0.0, gy],
                [CURVE_VB_W, gy],
                1.0,
                LineCap::Butt,
                t.text.alpha(0.055),
            );
    }

    // Zero baseline if inside range.
    if v_lo < 0.0 && v_hi > 0.0 {
        let y0 = (1.0 - ((0.0 - v_lo) / v_span).clamp(0.0, 1.0)) * CURVE_VB_H;
        shape = shape.line(
            [0.0, y0],
            [CURVE_VB_W, y0],
            1.0,
            LineCap::Butt,
            t.text.alpha(0.14),
        );
    }

    // Sample evaluated curve + subtle shaded area under curve.
    let n_pts = 180usize;
    let mut curve_pts = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let u = i as f32 / (n_pts - 1) as f32;
        let time = dur * f64::from(u);
        let value =
            history.map_or_else(|| track.eval(time), |h| h[i * (h.len() - 1) / (n_pts - 1)]);
        curve_pts.push(to_vb(time, value));
    }
    let mut area_pts = Vec::with_capacity(n_pts + 2);
    area_pts.extend_from_slice(&curve_pts);
    area_pts.push([CURVE_VB_W, CURVE_VB_H]);
    area_pts.push([0.0, CURVE_VB_H]);
    shape = shape
        .fill(area_pts, t.accent.alpha(0.09))
        .stroke(curve_pts, 2.0, t.accent);

    // Playhead indicator & live sample dot.
    let cur_t = if history.is_some() {
        dur
    } else {
        s.current_sample().seconds()
    };
    let cur_v = history
        .and_then(|h| h.back().copied())
        .unwrap_or_else(|| track.eval(cur_t));
    let [ph_x, ph_y] = to_vb(cur_t, cur_v);
    shape = shape
        .line(
            [ph_x, 0.0],
            [ph_x, CURVE_VB_H],
            1.2,
            LineCap::Butt,
            t.accent.alpha(0.65),
        )
        .rounded_rect([ph_x - 3.5, ph_y - 3.5, 7.0, 7.0], 3.5, t.accent);

    // Bézier tangent handles & keyframe diamonds.
    if let TrackKind::Curve(curve) = &track.kind {
        for (idx, k) in curve.keys.iter().enumerate() {
            let pk = to_vb(k.time, k.value);
            let is_sel = s.selected_key == Some(idx);

            if k.interp == Interp::Bezier {
                let (in_h, out_h) = curve.effective_handles(idx);
                let p_in = to_vb(k.time + f64::from(in_h[0]), k.value + in_h[1]);
                let p_out = to_vb(k.time + f64::from(out_h[0]), k.value + out_h[1]);
                let stem_col = if is_sel {
                    t.text.alpha(0.55)
                } else {
                    t.subtext.alpha(0.24)
                };
                shape = shape
                    .line(
                        p_in,
                        pk,
                        if is_sel { 1.4 } else { 1.0 },
                        LineCap::Round,
                        stem_col,
                    )
                    .line(
                        pk,
                        p_out,
                        if is_sel { 1.4 } else { 1.0 },
                        LineCap::Round,
                        stem_col,
                    );

                let knob_sz = if is_sel { 6.0 } else { 4.0 };
                let half = knob_sz * 0.5;
                let knob_col = if is_sel {
                    t.text
                } else {
                    t.subtext.alpha(0.55)
                };
                shape = shape
                    .rounded_rect(
                        [p_in[0] - half, p_in[1] - half, knob_sz, knob_sz],
                        half,
                        knob_col,
                    )
                    .rounded_rect(
                        [p_out[0] - half, p_out[1] - half, knob_sz, knob_sz],
                        half,
                        knob_col,
                    );
            }

            let r = if is_sel { 6.5 } else { 5.0 };
            if is_sel {
                shape = shape.fill(
                    [
                        [pk[0], pk[1] - (r + 2.0)],
                        [pk[0] + (r + 2.0), pk[1]],
                        [pk[0], pk[1] + (r + 2.0)],
                        [pk[0] - (r + 2.0), pk[1]],
                    ],
                    t.text,
                );
            }
            shape = shape.fill(
                [
                    [pk[0], pk[1] - r],
                    [pk[0] + r, pk[1]],
                    [pk[0], pk[1] + r],
                    [pk[0] - r, pk[1]],
                ],
                if is_sel { t.accent } else { t.text.alpha(0.85) },
            );
        }
    }

    row()
        .key("curve-editor-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(14.0)
        .py(8.0)
        .gap(8.0)
        .child(
            col()
                .key("y-axis-labels")
                .w(48.0)
                .h_full()
                .justify_between()
                .items_end()
                .child(text(format!("{v_hi:.2}")).font(TS_MICRO).color(t.muted))
                .child(text(format!("{v_mid:.2}")).font(TS_MICRO).color(t.muted))
                .child(text(format!("{v_lo:.2}")).font(TS_MICRO).color(t.muted)),
        )
        .child(
            el().key("fcurve-canvas")
                .grow(1.0)
                .h_full()
                .radius(4.0)
                .fill(t.bg)
                .border(1.0, t.hairline())
                .on_drag(|s: &mut StudioState, d: &mut Drag, _| {
                    let u = d.x / d.w.max(1.0);
                    let v = d.y / d.h.max(1.0);
                    s.drag_curve_canvas(d.phase, d.cancelled(), u, v, d.w, d.h);
                })
                .shape(shape),
        )
}

fn transport_bar(s: &StudioState) -> El {
    let t = &s.theme;
    let time_s = s.current_sample().seconds();
    let total_s = s.graph.scene.duration;
    let timecode = format!(
        "{} / {}   ·   {:.3}s / {:.2}s",
        s.frame,
        s.total_frames.saturating_sub(1),
        time_s,
        total_s
    );
    let frac = if s.total_frames <= 1 {
        0.0
    } else {
        (s.frame as f32 / (s.total_frames - 1) as f32).clamp(0.0, 1.0)
    };

    let transport_icon = |key: &str, sign: f32, home: bool, click: fn(&mut StudioState)| {
        let x = |v: f32| 8. + sign * v;
        let mut glyph = Shape::new().view_box(16., 16.);
        if home {
            glyph = glyph.fill([[x(-4.), 3.], [x(3.), 8.], [x(-4.), 13.]], t.subtext);
        } else {
            glyph = glyph.stroke([[x(-3.), 3.], [x(2.), 8.], [x(-3.), 13.]], 1.5, t.subtext);
        }
        glyph = glyph.line([x(5.), 3.], [x(5.), 13.], 1.5, LineCap::Round, t.subtext);
        el().key(key.to_owned())
            .size(24., 26.)
            .radius(4.)
            .items_center()
            .justify_center()
            .hover_fill(t.overlay)
            .on_press(click)
            .child(el().size(16., 16.).shape(glyph))
    };
    let play_btn = row()
        .key("btn-play")
        .size(34.0, 30.0)
        .radius(4.0)
        .items_center()
        .justify_center()
        .fill(t.accent)
        .hover_brightness(1.12)
        .press_brightness(0.90)
        .on_press(|s: &mut StudioState| s.playing = !s.playing)
        .child(
            text(if s.playing { "||" } else { "▶" })
                .font(TS_BTN)
                .color(accent_fg(t)),
        );

    let timeline = if s.audio.waveform_peaks.is_empty() {
        continuous_slider_phase(t, "timeline-scrubber", frac, |s: &mut StudioState, f, _| {
            s.set_frame_normalized(f)
        })
    } else {
        let mut wave = Shape::new().view_box(CURVE_VB_W, 32.);
        for (i, &peak) in s.audio.waveform_peaks.iter().enumerate() {
            let u = (i as f32 + 0.5) / s.audio.waveform_peaks.len() as f32;
            let x = u * CURVE_VB_W;
            let height = 1. + 11. * peak.clamp(0., 1.);
            wave = wave.line(
                [x, 16. - height],
                [x, 16. + height],
                1.7,
                LineCap::Round,
                if u <= frac {
                    t.accent
                } else {
                    t.muted.alpha(0.58)
                },
            );
        }
        let x = frac * CURVE_VB_W;
        wave = wave
            .line([x, 0.], [x, 32.], 1.6, LineCap::Butt, t.text)
            .fill([[x - 4., 0.], [x + 4., 0.], [x, 6.]], t.text);
        el().key("wave-scrubber").h(32.).shape(wave).on_drag(
            |s: &mut StudioState, d: &mut Drag, _| {
                if !d.cancelled() {
                    s.set_frame_normalized((d.x / d.w.max(1.)).clamp(0., 1.));
                }
            },
        )
    }
    .grow(1.)
    .min_w(0.);

    row()
        .key("transport-bar")
        .w_full()
        .h(52.0)
        .px(14.0)
        .gap(14.0)
        .center_y()
        .fill(t.surface)
        .border_sides([1.0, 0.0, 0.0, 0.0], t.hairline())
        .child(
            row()
                .key("transport-btns")
                .center_y()
                .gap(4.0)
                .child(transport_icon("btn-home", -1., true, |s| {
                    s.playing = false;
                    s.set_frame(0);
                }))
                .child(ghost_pill(t, "btn-prev30", "-30", false, |s| {
                    s.step_frame(-30);
                }))
                .child(transport_icon("btn-prev", -1., false, |s| {
                    s.step_frame(-1);
                }))
                .child(play_btn)
                .child(transport_icon("btn-next", 1., false, |s| {
                    s.step_frame(1);
                }))
                .child(ghost_pill(t, "btn-next30", "+30", false, |s| {
                    s.step_frame(30);
                }))
                .child(ghost_pill(t, "btn-loop", "Loop", s.looping, |s| {
                    s.looping = !s.looping;
                })),
        )
        .child(timeline)
        .child(
            text(timecode)
                .key("timecode")
                .w(184.)
                .font(TS_DETAIL)
                .color(t.subtext),
        )
}

fn continuous_slider_phase(
    t: &StudioTheme,
    key: &str,
    frac: f32,
    on_change: impl Fn(&mut StudioState, f32, Phase) + 'static,
) -> El {
    let frac = frac.clamp(0.0, 1.0);
    let mut track = row().key("track").w_full().h(4.0).radius(2.0).center_y();
    if frac > 0.002 {
        track = track.child(
            el().key("fill")
                .h(4.0)
                .radius(2.0)
                .fill(t.accent)
                .grow(frac),
        );
    }
    track = track.child(
        el().key("thumb")
            .size(12.0, 12.0)
            .radius(6.0)
            .fill(t.accent)
            .border(2.0, t.surface),
    );
    if 1.0 - frac > 0.002 {
        track = track.child(
            el().key("rem")
                .h(4.0)
                .radius(2.0)
                .fill(t.track_bg())
                .grow(1.0 - frac),
        );
    }

    el().key(key.to_string())
        .w_full()
        .h(20.0)
        .center_y()
        .on_drag(move |s: &mut StudioState, d: &mut Drag, _| {
            if d.phase == Phase::Up && d.cancelled() {
                return;
            }
            let f = (d.x / d.w.max(1.0)).clamp(0.0, 1.0);
            on_change(s, f, d.phase);
        })
        .child(track)
}

fn kv_section(t: &StudioTheme, title: &str, body_text: &str) -> El {
    col()
        .key(format!("sec-{title}"))
        .w_full()
        .gap(4.0)
        .child(text(title.to_string()).font(TS_SECTION).color(t.muted))
        .child(text(body_text.to_string()).font(TS_DETAIL).color(t.subtext))
}

fn h_divider(t: &StudioTheme) -> El {
    el().w_full().h(1.0).fill(t.hairline())
}

fn v_divider(t: &StudioTheme, h: f32) -> El {
    el().w(1.0).h(h).fill(t.hairline())
}

fn ghost_pill(
    t: &StudioTheme,
    key: &str,
    label: &str,
    active: bool,
    on_click: fn(&mut StudioState),
) -> El {
    el().key(key.to_string())
        .px(8.0)
        .py(4.0)
        .radius(4.0)
        .fill(if active {
            t.accent.alpha(0.14)
        } else {
            Color::TRANSPARENT
        })
        .hover_fill(if active {
            t.accent.alpha(0.22)
        } else {
            t.hover_bg()
        })
        .on_press(on_click)
        .child(text(label.to_string()).font(TS_BTN).color(if active {
            t.accent
        } else {
            t.subtext
        }))
}

fn mini_step(
    t: &StudioTheme,
    key: &str,
    label: &str,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    row()
        .key(key.to_string())
        .size(20.0, 20.0)
        .radius(5.0)
        .items_center()
        .justify_center()
        .fill(t.elevated)
        .hover_fill(t.overlay)
        .on_press(on_click)
        .child(text(label.to_string()).font(TS_DETAIL).color(t.text))
}
