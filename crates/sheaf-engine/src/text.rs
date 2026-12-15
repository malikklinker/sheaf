//! CPU Unicode math text layout/rasterization (`fontdue`) and PNG overlay decoding.

use anyhow::{Context, Result, ensure};
use fontdue::{
    Font, FontSettings,
    layout::{CoordinateSystem, Layout, LayoutSettings, TextStyle},
};
use std::io::BufReader;
use std::path::Path;
use std::sync::OnceLock;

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

/// Verifies that every non-newline character in `content` exists in the bundled font.
pub fn validate_text_glyphs(content: &str) -> Result<()> {
    let font = math_font();
    for ch in content.chars().filter(|c| *c != '\n' && *c != '\r') {
        ensure!(
            font.lookup_glyph_index(ch) != 0,
            "bundled font does not contain glyph for {ch:?}"
        );
    }
    Ok(())
}

/// Rasterizes multiline Unicode text into white RGBA8 pixels `(255, 255, 255, coverage)`.
///
/// Tinting and opacity are applied in linear HDR space on the GPU via `OVERLAY_WGSL`.
pub fn rasterize_text_rgba(content: &str, font_size: f32) -> Result<([u32; 2], Vec<u8>)> {
    ensure!(
        font_size.is_finite() && font_size > 0.0 && font_size <= 2048.0,
        "text font size must be finite and in (0, 2048], got {font_size}"
    );
    validate_text_glyphs(content)?;
    let font = math_font();

    let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
    layout.reset(&LayoutSettings {
        x: 2.0,
        y: 2.0,
        line_height: 1.15,
        ..Default::default()
    });
    layout.append(&[font], &TextStyle::new(content, font_size, 0));

    let mut glyphs = layout.glyphs().clone();
    if glyphs.is_empty() {
        return Ok(([4, 4], vec![0u8; 4 * 4 * 4]));
    }

    // Shift run so negative left/top bearings never clip against texture boundaries.
    let min_x = glyphs.iter().map(|g| g.x).fold(2.0_f32, f32::min);
    let min_y = glyphs.iter().map(|g| g.y).fold(2.0_f32, f32::min);
    let shift_x = (2.0 - min_x).ceil();
    let shift_y = (2.0 - min_y).ceil();
    for g in &mut glyphs {
        g.x += shift_x;
        g.y += shift_y;
    }

    let width = glyphs
        .iter()
        .map(|g| g.x + g.width as f32)
        .fold(4.0_f32, f32::max)
        .ceil() as u32
        + 3;
    let height = glyphs
        .iter()
        .map(|g| g.y + g.height as f32)
        .fold(layout.height() + shift_y, f32::max)
        .ceil() as u32
        + 3;

    ensure!(
        width <= 8192 && height <= 8192 && u64::from(width) * u64::from(height) <= 16_777_216,
        "text texture {width}x{height} exceeds supported dimensions"
    );

    let mut alpha = vec![0u8; (width * height) as usize];
    for g in &glyphs {
        let (_, bitmap) = font.rasterize_config(g.key);
        for y in 0..g.height {
            for x in 0..g.width {
                let px = g.x as i32 + x as i32;
                let py = g.y as i32 + y as i32;
                if px >= 0 && py >= 0 && px < width as i32 && py < height as i32 {
                    let dst = (py as u32 * width + px as u32) as usize;
                    alpha[dst] = alpha[dst].max(bitmap[y * g.width + x]);
                }
            }
        }
    }

    let mut rgba = Vec::with_capacity(alpha.len() * 4);
    for a in alpha {
        rgba.extend_from_slice(&[255, 255, 255, a]);
    }
    Ok(([width, height], rgba))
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
}
