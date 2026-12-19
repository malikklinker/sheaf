//! CPU Unicode math text layout/rasterization (`fontdue`), template interpolation,
//! cached `typst` math typesetting, and PNG overlay decoding.

use anyhow::{Context, Result, ensure};
use fontdue::{
    Font, FontSettings,
    layout::{CoordinateSystem, Layout, LayoutSettings, TextStyle},
};
use sheaf_graph::{ParamValue, TextAlign, Track, TrackId};
use std::collections::{BTreeMap, HashMap};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

fn math_font() -> &'static Font {
    static FONT: OnceLock<Font> = OnceLock::new();
    FONT.get_or_init(|| {
        Font::from_bytes(
            include_bytes!("../../../assets/DejaVuSans.ttf") as &[u8],
            FontSettings::default(),
        )
        .expect("bundled DejaVuSans.ttf must be valid")
    })
}

static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Font>>>> = OnceLock::new();

pub(crate) fn clear_font_cache() {
    if let Some(cache) = CACHE.get() {
        cache.lock().expect("font cache lock").clear();
    }
}

fn load_custom_font(path: &Path) -> Result<Arc<Font>> {
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let canonical = path.to_path_buf();
    if let Some(existing) = cache.lock().expect("font cache lock").get(&canonical) {
        return Ok(existing.clone());
    }
    let bytes =
        std::fs::read(path).with_context(|| format!("read custom font {}", path.display()))?;
    let font = Arc::new(
        Font::from_bytes(bytes, FontSettings::default())
            .map_err(|e| anyhow::anyhow!("parse font {}: {e}", path.display()))?,
    );
    cache
        .lock()
        .expect("font cache lock")
        .insert(canonical, font.clone());
    Ok(font)
}

fn with_font<T>(font_path: Option<&Path>, f: impl FnOnce(&Font) -> T) -> Result<T> {
    match font_path {
        Some(p) => {
            let loaded = load_custom_font(p)?;
            Ok(f(loaded.as_ref()))
        }
        None => Ok(f(math_font())),
    }
}

/// Evaluates `{time:.2}`, `{frame}`, and `{track_name:+.2}` placeholders against current state.
pub fn interpolate_text_template(
    template: &str,
    time: f64,
    frame: u64,
    tracks: &BTreeMap<TrackId, Track>,
    live_overrides: &HashMap<TrackId, f32>,
) -> String {
    if !template.contains('{') {
        return template.to_string();
    }
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            out.push_str(&rest[open..]);
            return out;
        };
        let token = &after_open[..close];
        rest = &after_open[close + 1..];

        let (key, fmt_spec) = token
            .split_once(':')
            .map_or((token, None), |(k, s)| (k, Some(s)));
        let formatted = match key {
            "frame" => Some(frame.to_string()),
            "time" => Some(format_float_spec(time, fmt_spec)),
            _ => {
                let tid = TrackId(key.to_string());
                if let Some(&live_val) = live_overrides.get(&tid) {
                    Some(format_float_spec(f64::from(live_val), fmt_spec))
                } else {
                    tracks
                        .get(&tid)
                        .map(|tr| format_float_spec(f64::from(tr.eval(time)), fmt_spec))
                }
            }
        };

        if let Some(val_str) = formatted {
            out.push_str(&val_str);
        } else {
            out.push('{');
            out.push_str(token);
            out.push('}');
        }
    }
    out.push_str(rest);
    out
}

fn format_float_spec(value: f64, spec: Option<&str>) -> String {
    let Some(spec) = spec else {
        return ParamValue::Float(value as f32).to_string();
    };
    let (show_plus, body) = match spec.strip_prefix('+') {
        Some(rest) => (true, rest),
        None => (false, spec),
    };
    let prec = body
        .strip_prefix('.')
        .and_then(|s| s.trim_end_matches('f').parse::<usize>().ok())
        .unwrap_or(2)
        .min(6);
    if show_plus {
        format!("{value:+.*}", prec)
    } else {
        format!("{value:.*}", prec)
    }
}

/// Verifies that every non-newline character in `content` exists in the font.
pub fn validate_text_glyphs_with_font(content: &str, font_path: Option<&Path>) -> Result<()> {
    with_font(font_path, |font| {
        for ch in content.chars().filter(|c| *c != '\n' && *c != '\r') {
            ensure!(
                font.lookup_glyph_index(ch) != 0,
                "font does not contain glyph for {ch:?}"
            );
        }
        Ok(())
    })?
}

/// Verifies that every non-newline character in `content` exists in the bundled font.
pub fn validate_text_glyphs(content: &str) -> Result<()> {
    validate_text_glyphs_with_font(content, None)
}

/// Rasterizes multiline Unicode text with alignment, kinetic per-glyph reveal, and optional font.
pub fn rasterize_text_kinetic(
    content: &str,
    font_size: f32,
    align: TextAlign,
    reveal: f32,
    font_path: Option<&Path>,
) -> Result<([u32; 2], Vec<u8>)> {
    ensure!(
        font_size.is_finite() && font_size > 0.0 && font_size <= 2048.0,
        "text font size must be finite and in (0, 2048], got {font_size}"
    );
    let reveal = reveal.clamp(0.0, 1.0);
    if font_path.is_some() || !content.contains('{') {
        validate_text_glyphs_with_font(content, font_path)?;
    }

    with_font(font_path, |font| {
        let lines: Vec<&str> = content.split('\n').collect();
        let line_step = font_size * 1.15;
        let mut line_glyphs = Vec::with_capacity(lines.len());
        let mut line_widths = Vec::with_capacity(lines.len());
        let mut max_line_w = 0.0_f32;
        let mut layout = Layout::new(CoordinateSystem::PositiveYDown);

        for (line_idx, line) in lines.iter().enumerate() {
            layout.reset(&LayoutSettings {
                x: 2.0,
                y: 2.0 + (line_idx as f32) * line_step,
                line_height: 1.15,
                ..Default::default()
            });
            let clean = line.trim_end_matches('\r');
            layout.append(&[font], &TextStyle::new(clean, font_size, 0));
            let glyphs = layout.glyphs().clone();
            let min_x = glyphs.iter().map(|g| g.x).fold(2.0_f32, f32::min);
            let max_x = glyphs
                .iter()
                .map(|g| g.x + g.width as f32)
                .fold(2.0_f32, f32::max);
            let w = (max_x - min_x).max(0.0);
            max_line_w = max_line_w.max(w);
            line_widths.push((min_x, w));
            line_glyphs.push(glyphs);
        }

        let mut all_glyphs = Vec::new();
        for (glyphs, (min_x, w)) in line_glyphs.into_iter().zip(line_widths) {
            let align_shift = match align {
                TextAlign::Left => 2.0 - min_x,
                TextAlign::Center => 2.0 - min_x + 0.5 * (max_line_w - w),
                TextAlign::Right => 2.0 - min_x + (max_line_w - w),
            };
            for mut g in glyphs {
                g.x += align_shift;
                all_glyphs.push(g);
            }
        }

        if all_glyphs.is_empty() {
            return Ok(([4, 4], vec![0u8; 4 * 4 * 4]));
        }

        let min_x = all_glyphs.iter().map(|g| g.x).fold(2.0_f32, f32::min);
        let min_y = all_glyphs.iter().map(|g| g.y).fold(2.0_f32, f32::min);
        let shift_x = (2.0 - min_x).ceil();
        let shift_y = (2.0 - min_y).ceil();
        for g in &mut all_glyphs {
            g.x += shift_x;
            g.y += shift_y;
        }

        let slide_pad = (font_size * 0.24).ceil();
        let width = all_glyphs
            .iter()
            .map(|g| g.x + g.width as f32)
            .fold(4.0_f32, f32::max)
            .ceil() as u32
            + 3;
        let height = all_glyphs
            .iter()
            .map(|g| g.y + g.height as f32)
            .fold((lines.len() as f32) * line_step + shift_y, f32::max)
            .ceil() as u32
            + slide_pad as u32
            + 3;

        ensure!(
            width <= 8192 && height <= 8192 && u64::from(width) * u64::from(height) <= 16_777_216,
            "text texture {width}x{height} exceeds supported dimensions"
        );

        let visible_count = all_glyphs
            .iter()
            .filter(|g| g.width > 0 && g.height > 0)
            .count()
            .max(1);
        let span = (1.0 / (visible_count as f32 * 0.22 + 1.0)).clamp(0.14, 0.45);
        let mut vis_idx = 0usize;
        let mut alpha = vec![0u8; (width * height) as usize];

        for g in &all_glyphs {
            let (cov_mul, dy) = if reveal >= 0.9999 || g.width == 0 || g.height == 0 {
                (1.0_f32, 0.0_f32)
            } else {
                let frac = if visible_count <= 1 {
                    0.0
                } else {
                    vis_idx as f32 / (visible_count - 1) as f32
                };
                vis_idx += 1;
                let t0 = frac * (1.0 - span);
                let u = ((reveal - t0) / span).clamp(0.0, 1.0);
                let eased = 1.0 - (1.0 - u).powi(3);
                (eased, (1.0 - eased) * font_size * 0.22)
            };

            if cov_mul <= 1e-4 {
                continue;
            }
            let (_, bitmap) = font.rasterize_config(g.key);
            let y_shift = dy.round() as i32;
            for y in 0..g.height {
                for x in 0..g.width {
                    let px = g.x.round() as i32 + x as i32;
                    let py = g.y.round() as i32 + y as i32 + y_shift;
                    if px >= 0 && py >= 0 && px < width as i32 && py < height as i32 {
                        let dst = (py as u32 * width + px as u32) as usize;
                        let val = (f32::from(bitmap[y * g.width + x]) * cov_mul)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        alpha[dst] = alpha[dst].max(val);
                    }
                }
            }
        }

        let mut rgba = Vec::with_capacity(alpha.len() * 4);
        for a in alpha {
            rgba.extend_from_slice(&[255, 255, 255, a]);
        }
        Ok(([width, height], rgba))
    })?
}

/// Rasterizes multiline Unicode text into white RGBA8 pixels `(255, 255, 255, coverage)`.
pub fn rasterize_text_rgba(content: &str, font_size: f32) -> Result<([u32; 2], Vec<u8>)> {
    rasterize_text_kinetic(content, font_size, TextAlign::Left, 1.0, None)
}

/// Compiles Typst markup (cached on disk by content hash) into RGBA8 pixels with transparent background.
pub fn render_typst_rgba(source: &str, ppi: f32) -> Result<([u32; 2], Vec<u8>)> {
    ensure!(
        ppi.is_finite() && (72.0..=1200.0).contains(&ppi),
        "typst ppi must be in [72, 1200], got {ppi}"
    );
    let doc = if source.contains("#set page") {
        source.to_string()
    } else {
        format!(
            "#set page(width: auto, height: auto, margin: 6pt, fill: none)\n#set text(fill: white, size: 22pt)\n{source}\n"
        )
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(doc.as_bytes());
    hasher.update(&ppi.to_bits().to_le_bytes());
    let hash = hasher.finalize().to_hex();

    let cache_dir = std::env::temp_dir().join("sheaf-typst-cache");
    std::fs::create_dir_all(&cache_dir)
        .with_context(|| format!("create typst cache {}", cache_dir.display()))?;
    let typ_path = cache_dir.join(format!("{hash}.typ"));
    let png_path = cache_dir.join(format!("{hash}.png"));

    if !png_path.exists() {
        std::fs::write(&typ_path, &doc)
            .with_context(|| format!("write typst source {}", typ_path.display()))?;
        let tmp_png = cache_dir.join(format!(".{hash}.{}.tmp.png", std::process::id()));
        let output = Command::new("typst")
            .args(["compile", "--format", "png", "--ppi"])
            .arg(format!("{ppi:.1}"))
            .arg(&typ_path)
            .arg(&tmp_png)
            .output()
            .context("invoke `typst compile` (is typst in PATH?)")?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&tmp_png);
            anyhow::bail!(
                "typst compile failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        std::fs::rename(&tmp_png, &png_path)
            .with_context(|| format!("publish cached typst PNG {}", png_path.display()))?;
    }

    load_png_rgba(&png_path)
}

/// Decodes an 8-bit PNG (RGB, RGBA, Grayscale, or GrayscaleAlpha) into tightly packed RGBA8 bytes.
pub fn load_png_rgba(path: &Path) -> Result<([u32; 2], Vec<u8>)> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("open PNG overlay {}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("read PNG header {}", path.display()))?;
    let buf_len = reader
        .output_buffer_size()
        .context("PNG output buffer size overflow")?;
    let mut buf = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .with_context(|| format!("decode PNG pixels {}", path.display()))?;
    let raw = &buf[..info.buffer_size()];

    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => raw
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => raw
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Grayscale => raw.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        other => anyhow::bail!("unsupported PNG color type {other:?} in {}", path.display()),
    };

    Ok(([info.width, info.height], rgba))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sheaf_graph::{CurveKey, FCurve, TrackKind};

    #[test]
    fn rasterizes_unicode_math_text_with_nonzero_alpha() {
        let ([w, h], rgba) = rasterize_text_rgba("H₁(X) = ker ∂₁ / im ∂₂", 48.0).unwrap();
        assert!(w > 50 && h > 20);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let nonzero_alpha = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count();
        assert!(nonzero_alpha > 100, "expected rendered glyph pixels");
    }

    #[test]
    fn interpolates_template_placeholders_and_renders_typst() {
        let mut tracks = BTreeMap::new();
        tracks.insert(
            TrackId::from("energy"),
            Track {
                id: TrackId::from("energy"),
                kind: TrackKind::Curve(FCurve::new(vec![CurveKey::new(0.0, 1.25)])),
            },
        );
        let live = HashMap::from([(TrackId::from("bass"), 0.875_f32)]);
        let s = interpolate_text_template(
            "E={energy:.2}  B={bass:.2}  t={time:.1}s  f={frame}  keep={unknown}",
            2.5,
            150,
            &tracks,
            &live,
        );
        assert_eq!(s, "E=1.25  B=0.88  t=2.5s  f=150  keep={unknown}");

        let ([w, h], rgba) =
            render_typst_rgba("$ integral_0^oo e^(-x^2) dif x = sqrt(pi)/2 $", 216.0).unwrap();
        assert!(w > 40 && h > 20);
        let nonzero = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count();
        assert!(nonzero > 150, "expected typst rendered math pixels");
    }
}
