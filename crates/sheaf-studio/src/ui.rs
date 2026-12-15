//! Declarative Rune UI for `sheaf-studio`: header bar, pass graph, live viewport,
//! Naga-reflected parameter inspector, and interactive frame timeline.

use crate::compositor::VIEWPORT_SLOT;
use crate::state::StudioState;
use rune::tok::TextStyle;
use rune::{Color, Cx, El, ScrollSpec, col, el, row, spacer, text};
use sheaf_graph::NodeKind;

fn hex(code: &str) -> Color {
    rune::hex(code).expect("valid hex color literal")
}

/// Replaces math glyphs missing from the UI monospace font and caps card subtitle width.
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
    let count = cleaned.chars().count();
    if count <= max_chars {
        cleaned
    } else {
        let keep = max_chars.saturating_sub(1);
        let mut out: String = cleaned.chars().take(keep).collect();
        out.push('…');
        out
    }
}

const BG_WINDOW: &str = "#090d16";
const BG_PANEL: &str = "#101726";
const BG_CARD: &str = "#162033";
const BG_CARD_ACTIVE: &str = "#1d2c46";
const BG_VIEWPORT: &str = "#05080f";
const BORDER_SUBTLE: &str = "#23324d";
const ACCENT_CYAN: &str = "#38bdf8";
const ACCENT_MAGENTA: &str = "#e879f9";
const ACCENT_GOLD: &str = "#facc15";
const ACCENT_EMERALD: &str = "#34d399";
const ACCENT_RED: &str = "#f87171";
const TEXT_PRIMARY: &str = "#f1f5f9";
const TEXT_MUTED: &str = "#94a3b8";

const TS_BRAND: TextStyle = TextStyle::new(13.0, 700.0);
const TS_HEADING: TextStyle = TextStyle::new(11.5, 600.0);
const TS_BODY: TextStyle = TextStyle::new(12.5, 400.0);
const TS_LABEL: TextStyle = TextStyle::new(11.5, 500.0);
const TS_MONO: TextStyle = TextStyle::new(11.5, 500.0).mono();
const TS_MICRO: TextStyle = TextStyle::new(10.5, 500.0).mono();

pub fn view(s: &StudioState, _: &mut Cx<StudioState>) -> El {
    let mut root = col()
        .key("studio-root")
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(hex(BG_WINDOW))
        .child(header_bar(s));

    if let Some(err) = &s.last_error {
        let single_line = err.lines().next().unwrap_or(err.as_str()).to_string();
        root = root.child(
            row()
                .key("error-banner")
                .w_full()
                .h(28.0)
                .px(14.0)
                .center_y()
                .fill(hex(ACCENT_RED).alpha(0.18))
                .border(1.0, hex(ACCENT_RED).alpha(0.45))
                .child(
                    text(format!("Error (showing last valid frame): {single_line}"))
                        .key("err-text")
                        .font(TS_MONO)
                        .color(hex(ACCENT_RED)),
                ),
        );
    }

    let workspace = row()
        .key("workspace")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(1.0)
        .fill(hex(BORDER_SUBTLE))
        .child(pass_graph_panel(s))
        .child(viewport_panel(s))
        .child(inspector_panel(s));

    root.child(workspace).child(transport_bar(s))
}

fn header_bar(s: &StudioState) -> El {
    let scene_name = s
        .scene_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("scene.sheaf");
    let view_label = match &s.inspect_node {
        Some(id) => format!("VIEW: {id}"),
        None => format!("VIEW: {} (OUT)", s.graph.output),
    };
    let pool_info = format!(
        "{} passes · pool {} alloc / {} peak",
        s.last_pass_count, s.last_pool_stats.allocated, s.last_pool_stats.peak_live
    );

    row()
        .key("header-bar")
        .w_full()
        .h(44.0)
        .px(14.0)
        .center_y()
        .justify_between()
        .fill(hex(BG_PANEL))
        .border_sides([0.0, 0.0, 1.0, 0.0], hex(BORDER_SUBTLE))
        .child(
            row()
                .key("hdr-left")
                .center_y()
                .gap(10.0)
                .child(
                    el().key("brand-pill")
                        .px(8.0)
                        .py(4.0)
                        .radius(5.0)
                        .fill(hex(ACCENT_CYAN).alpha(0.18))
                        .child(text("SHEAF STUDIO").font(TS_BRAND).color(hex(ACCENT_CYAN))),
                )
                .child(
                    text(format!(
                        "{scene_name}  ({}x{} @ {}fps)",
                        s.graph.scene.width, s.graph.scene.height, s.graph.scene.fps
                    ))
                    .key("scene-meta")
                    .font(TS_LABEL)
                    .color(hex(TEXT_PRIMARY)),
                )
                .child(
                    el().key("view-pill")
                        .px(8.0)
                        .py(3.0)
                        .radius(5.0)
                        .fill(if s.inspect_node.is_some() {
                            hex(ACCENT_GOLD).alpha(0.18)
                        } else {
                            hex(BG_CARD)
                        })
                        .on_press(|s: &mut StudioState| s.set_inspect_node(None))
                        .child(
                            text(view_label)
                                .font(TS_MONO)
                                .color(if s.inspect_node.is_some() {
                                    hex(ACCENT_GOLD)
                                } else {
                                    hex(TEXT_MUTED)
                                }),
                        ),
                ),
        )
        .child(
            row()
                .key("hdr-right")
                .center_y()
                .gap(8.0)
                .child(
                    text(pool_info)
                        .key("pool-stats")
                        .font(TS_MICRO)
                        .color(hex(TEXT_MUTED)),
                )
                .child(action_button("reload-btn", "Reload", false, |s| {
                    s.reload_from_disk();
                }))
                .child(action_button(
                    "save-btn",
                    if s.dirty { "Save *" } else { "Save" },
                    s.dirty,
                    |s| {
                        s.save_scene();
                    },
                )),
        )
}

fn pass_graph_panel(s: &StudioState) -> El {
    let mut list = col()
        .key("pass-list")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(6.0)
        .scroll(ScrollSpec::default());

    for pass in &s.compiled.passes {
        let node = &s.graph.nodes[pass.node_index];
        let node_id = node.id.clone();
        let is_selected = s.selected_node == node_id;
        let is_viewed = s.inspect_node.as_ref() == Some(&node_id)
            || (s.inspect_node.is_none() && node_id == s.graph.output);

        let (kind_tag, accent_hex, subtitle) = match &node.kind {
            NodeKind::Shader { path, inputs, .. } => {
                let deps: Vec<_> = inputs.values().map(|id| id.as_str()).collect();
                let sub = if deps.is_empty() {
                    path.clone()
                } else {
                    format!("← {} · {path}", deps.join(", "))
                };
                ("SHADER", ACCENT_CYAN, sub)
            }
            NodeKind::Composite { base, layers } => (
                "COMP",
                ACCENT_EMERALD,
                format!("← {base} + {} layer(s)", layers.len()),
            ),
            NodeKind::Text { content, .. } => ("TEXT", ACCENT_GOLD, content.replace('\n', " ")),
            NodeKind::Overlay { path, .. } => ("IMG", ACCENT_MAGENTA, path.clone()),
            NodeKind::Feedback { source, .. } => {
                ("FEED", ACCENT_MAGENTA, format!("↺ prev({source})"))
            }
        };

        let sel_id = node_id.clone();
        let view_id = node_id.clone();

        let card = col()
            .key(format!("pass-card-{}", node_id.0))
            .w_full()
            .padding(9.0)
            .gap(4.0)
            .radius(6.0)
            .fill(if is_selected {
                hex(BG_CARD_ACTIVE)
            } else {
                hex(BG_CARD)
            })
            .border(
                1.0,
                if is_selected {
                    hex(ACCENT_CYAN).alpha(0.65)
                } else {
                    hex(BORDER_SUBTLE)
                },
            )
            .on_press(move |s: &mut StudioState| {
                s.selected_node = sel_id.clone();
            })
            .child(
                row()
                    .key("card-top")
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(
                        row()
                            .key("card-id-row")
                            .center_y()
                            .gap(6.0)
                            .child(
                                el().key("tag")
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(hex(accent_hex).alpha(0.18))
                                    .child(text(kind_tag).font(TS_MICRO).color(hex(accent_hex))),
                            )
                            .child(
                                text(format!("[{}] {}", pass.pass_index, node_id))
                                    .font(TS_LABEL)
                                    .color(hex(TEXT_PRIMARY)),
                            ),
                    )
                    .child(
                        el().key("view-btn")
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(if is_viewed {
                                hex(ACCENT_GOLD).alpha(0.22)
                            } else {
                                hex(BG_PANEL)
                            })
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
                                text(if is_viewed { "LIVE" } else { "View" })
                                    .font(TS_MICRO)
                                    .color(if is_viewed {
                                        hex(ACCENT_GOLD)
                                    } else {
                                        hex(TEXT_MUTED)
                                    }),
                            ),
                    ),
            )
            .child(
                row()
                    .key("card-sub")
                    .w_full()
                    .center_y()
                    .justify_between()
                    .gap(6.0)
                    .child(
                        text(format_pass_subtitle(&subtitle, 25))
                            .font(TS_MICRO)
                            .color(hex(TEXT_MUTED)),
                    )
                    .child(
                        text(format!("live→p{}", pass.last_use_pass))
                            .font(TS_MICRO)
                            .color(hex(TEXT_MUTED)),
                    ),
            );

        list = list.child(card);
    }

    col()
        .key("pass-graph-panel")
        .w(275.0)
        .h_full()
        .min_h(0.0)
        .padding(12.0)
        .gap(10.0)
        .fill(hex(BG_PANEL))
        .child(
            row()
                .key("pg-header")
                .w_full()
                .center_y()
                .justify_between()
                .child(text("PASS GRAPH").font(TS_HEADING).color(hex(TEXT_MUTED)))
                .child(
                    text(format!("target: {}", s.compiled.target))
                        .font(TS_MICRO)
                        .color(hex(ACCENT_CYAN)),
                ),
        )
        .child(list)
}

fn viewport_panel(s: &StudioState) -> El {
    let badge = match &s.inspect_node {
        Some(id) => format!("Inspecting pass `{id}` (upstream only)"),
        None => format!("Final Output `{}` (ACES + sRGB)", s.graph.output),
    };

    col()
        .key("viewport-panel")
        .grow(1.0)
        .h_full()
        .min_h(0.0)
        .padding(12.0)
        .gap(8.0)
        .fill(hex(BG_VIEWPORT))
        .child(
            row()
                .key("vp-top")
                .w_full()
                .center_y()
                .justify_between()
                .child(text(badge).font(TS_MICRO).color(hex(TEXT_MUTED)))
                .child(
                    text(format!(
                        "{}x{} · Rgba16Float HDR",
                        s.graph.scene.width, s.graph.scene.height
                    ))
                    .font(TS_MICRO)
                    .color(hex(TEXT_MUTED)),
                ),
        )
        .child(
            rune::effect(VIEWPORT_SLOT)
                .key("viewport-effect")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .radius(6.0)
                .border(1.0, hex(BORDER_SUBTLE)),
        )
}

fn inspector_panel(s: &StudioState) -> El {
    let mut body = col()
        .key("inspector-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(8.0)
        .scroll(ScrollSpec::default());

    let node_id = s.selected_node.clone();
    if let Some(node) = s.graph.node(&node_id) {
        match &node.kind {
            NodeKind::Shader { path, inputs, .. } => {
                body = body.child(info_card("WGSL SOURCE", path));
                if !inputs.is_empty() {
                    let wire_str = inputs
                        .iter()
                        .map(|(k, v)| format!("{k} ← {v}"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    body = body.child(info_card("TEXTURE SOCKETS", &wire_str));
                }

                if let Some(refl) = s.reflected.get(&node_id)
                    && let Some(block) = &refl.uniform_block
                {
                    body = body.child(
                        text(format!(
                            "NAGA UNIFORMS ({} B @ binding {})",
                            block.total_size, block.binding
                        ))
                        .key("naga-hdr")
                        .font(TS_HEADING)
                        .color(hex(TEXT_MUTED)),
                    );

                    for field in &block.fields {
                        let is_builtin =
                            matches!(field.name.as_str(), "time" | "frame" | "resolution");
                        let value_info = s.effective_param(&node_id, &field.name);
                        let value_str = if is_builtin {
                            match field.name.as_str() {
                                "time" => format!("{:.3}s", s.current_sample().seconds()),
                                "frame" => format!("{}", s.frame),
                                "resolution" => {
                                    format!("[{}, {}]", s.graph.scene.width, s.graph.scene.height)
                                }
                                _ => "-".to_string(),
                            }
                        } else {
                            match value_info {
                                Some((val, _)) => format!("{val}"),
                                None => "-".to_string(),
                            }
                        };
                        let is_anim = value_info.is_some_and(|(_, a)| a);

                        let mut row_ctrl = row()
                            .key(format!("u-row-{}", field.name))
                            .w_full()
                            .center_y()
                            .justify_between()
                            .child(text(value_str).font(TS_MONO).color(if is_builtin {
                                hex(TEXT_MUTED)
                            } else if is_anim {
                                hex(ACCENT_GOLD)
                            } else {
                                hex(ACCENT_CYAN)
                            }));

                        if !is_builtin {
                            let n_dec = node_id.clone();
                            let f_dec = field.name.clone();
                            let n_inc = node_id.clone();
                            let f_inc = field.name.clone();
                            row_ctrl = row_ctrl.child(
                                row()
                                    .key("step-btns")
                                    .gap(4.0)
                                    .child(stepper_btn("dec", "−", move |s| {
                                        s.adjust_shader_param(&n_dec, &f_dec, -1.0);
                                    }))
                                    .child(stepper_btn("inc", "+", move |s| {
                                        s.adjust_shader_param(&n_inc, &f_inc, 1.0);
                                    })),
                            );
                        }

                        let meta = match field.range {
                            Some((lo, hi)) => {
                                format!("{} · +{}B · [{lo}..{hi}]", field.ty, field.offset)
                            }
                            None => format!("{} · +{}B", field.ty, field.offset),
                        };

                        body = body.child(
                            col()
                                .key(format!("field-{}", field.name))
                                .w_full()
                                .padding(8.0)
                                .gap(4.0)
                                .radius(6.0)
                                .fill(hex(BG_CARD))
                                .border(1.0, hex(BORDER_SUBTLE))
                                .child(
                                    row()
                                        .key("f-top")
                                        .w_full()
                                        .center_y()
                                        .justify_between()
                                        .child(
                                            text(field.name.clone())
                                                .font(TS_LABEL)
                                                .color(hex(TEXT_PRIMARY)),
                                        )
                                        .child(
                                            text(if is_builtin {
                                                "builtin"
                                            } else if is_anim {
                                                "keyframed"
                                            } else {
                                                "const"
                                            })
                                            .font(TS_MICRO)
                                            .color(hex(TEXT_MUTED)),
                                        ),
                                )
                                .child(row_ctrl)
                                .child(text(meta).font(TS_MICRO).color(hex(TEXT_MUTED))),
                        );
                    }
                }
            }
            NodeKind::Composite { base, layers } => {
                let mut desc = format!("base: {base}");
                for l in layers {
                    desc.push_str(&format!("\n+ {} ({})", l.source, l.blend));
                }
                body = body.child(info_card("COMPOSITE STACK", &desc));
            }
            NodeKind::Text { content, .. } => {
                body = body.child(info_card("TEXT CONTENT", content));
            }
            NodeKind::Overlay { path, .. } => {
                body = body.child(info_card("OVERLAY PNG", path));
            }
            NodeKind::Feedback { source, init } => {
                let init_str = init
                    .as_ref()
                    .map_or_else(|| "none (clear)".to_string(), |n| n.0.clone());
                body = body.child(info_card(
                    "CROSS-FRAME FEEDBACK",
                    &format!("source(t-1): {source}\ninit: {init_str}"),
                ));
            }
        }
    }

    col()
        .key("inspector-panel")
        .w(310.0)
        .h_full()
        .min_h(0.0)
        .padding(12.0)
        .gap(10.0)
        .fill(hex(BG_PANEL))
        .child(
            row()
                .key("insp-header")
                .w_full()
                .center_y()
                .justify_between()
                .child(text("INSPECTOR").font(TS_HEADING).color(hex(TEXT_MUTED)))
                .child(
                    text(s.selected_node.0.clone())
                        .font(TS_MONO)
                        .color(hex(ACCENT_CYAN)),
                ),
        )
        .child(body)
}

fn transport_bar(s: &StudioState) -> El {
    let time_s = s.current_sample().seconds();
    let total_s = s.graph.scene.duration;
    let timecode = format!(
        "Frame {:>5} / {}   ·   {:.3}s / {:.2}s",
        s.frame,
        s.total_frames.saturating_sub(1),
        time_s,
        total_s
    );

    // 24 clickable timeline segments for direct visual scrubbing
    let segments = 24u64;
    let active_seg = if s.total_frames <= 1 {
        0
    } else {
        (s.frame * (segments - 1)) / (s.total_frames - 1)
    };
    let mut scrubber = row().key("scrubber").grow(1.0).h(14.0).gap(2.0).center_y();
    for seg in 0..segments {
        let target_frame = if s.total_frames <= 1 {
            0
        } else {
            (seg * (s.total_frames - 1)) / (segments - 1)
        };
        let passed = seg <= active_seg;
        scrubber = scrubber.child(
            el().key(format!("seg-{seg}"))
                .grow(1.0)
                .h(if seg == active_seg { 12.0 } else { 7.0 })
                .radius(2.0)
                .fill(if seg == active_seg {
                    hex(ACCENT_GOLD)
                } else if passed {
                    hex(ACCENT_CYAN)
                } else {
                    hex(BG_CARD)
                })
                .on_press(move |s: &mut StudioState| {
                    s.playing = false;
                    s.set_frame(target_frame);
                }),
        );
    }

    row()
        .key("transport-bar")
        .w_full()
        .h(48.0)
        .px(14.0)
        .gap(12.0)
        .center_y()
        .fill(hex(BG_PANEL))
        .border_sides([1.0, 0.0, 0.0, 0.0], hex(BORDER_SUBTLE))
        .child(
            row()
                .key("transport-btns")
                .center_y()
                .gap(6.0)
                .child(action_button("btn-home", "|<", false, |s| {
                    s.playing = false;
                    s.set_frame(0);
                }))
                .child(action_button("btn-prev30", "-30", false, |s| {
                    s.step_frame(-30)
                }))
                .child(action_button("btn-prev", "<", false, |s| s.step_frame(-1)))
                .child(action_button(
                    "btn-play",
                    if s.playing { "Pause" } else { "Play" },
                    s.playing,
                    |s| s.playing = !s.playing,
                ))
                .child(action_button("btn-next", ">", false, |s| s.step_frame(1)))
                .child(action_button("btn-next30", "+30", false, |s| {
                    s.step_frame(30)
                }))
                .child(action_button("btn-loop", "Loop", s.looping, |s| {
                    s.looping = !s.looping;
                })),
        )
        .child(scrubber)
        .child(spacer().w(4.0))
        .child(
            text(timecode)
                .key("timecode")
                .font(TS_MONO)
                .color(hex(TEXT_PRIMARY)),
        )
}

fn info_card(title: &str, body: &str) -> El {
    col()
        .key(format!("info-{title}"))
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(6.0)
        .fill(hex(BG_CARD))
        .border(1.0, hex(BORDER_SUBTLE))
        .child(
            text(title.to_string())
                .font(TS_MICRO)
                .color(hex(TEXT_MUTED)),
        )
        .child(
            text(body.to_string())
                .font(TS_BODY)
                .color(hex(TEXT_PRIMARY)),
        )
}

fn action_button(
    key_id: &'static str,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    el().key(key_id)
        .px(9.0)
        .py(4.0)
        .radius(5.0)
        .fill(if active {
            hex(ACCENT_CYAN).alpha(0.22)
        } else {
            hex(BG_CARD)
        })
        .border(
            1.0,
            if active {
                hex(ACCENT_CYAN).alpha(0.65)
            } else {
                hex(BORDER_SUBTLE)
            },
        )
        .on_press(on_click)
        .child(text(label).font(TS_LABEL).color(if active {
            hex(ACCENT_CYAN)
        } else {
            hex(TEXT_PRIMARY)
        }))
}

fn stepper_btn(
    key_id: &'static str,
    label: &'static str,
    on_click: impl Fn(&mut StudioState) + 'static,
) -> El {
    el().key(key_id)
        .w(22.0)
        .h(20.0)
        .center()
        .radius(4.0)
        .fill(hex(BG_PANEL))
        .border(1.0, hex(BORDER_SUBTLE))
        .on_press(on_click)
        .child(text(label).font(TS_MONO).color(hex(TEXT_PRIMARY)))
}
