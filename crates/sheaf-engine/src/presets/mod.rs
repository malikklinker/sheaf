//! Embedded WGSL passes use the same reflection and pipeline cache as scene files.
use anyhow::{Context, Result};
use std::{borrow::Cow, path::Path};

pub const PREFIX: &str = "preset:";

pub struct Preset {
    pub name: &'static str,
    pub description: &'static str,
    pub source: &'static str,
}

macro_rules! preset {
    ($name:literal, $description:literal) => {
        Preset {
            name: $name,
            description: $description,
            source: include_str!(concat!($name, ".wgsl")),
        }
    };
}

pub const PRESETS: &[Preset] = &[
    preset!("glow", "Single-pass radial highlight halo (src)"),
    preset!(
        "bloom_h",
        "Soft highlight extraction and horizontal blur (src)"
    ),
    preset!("bloom_v", "Vertical blur and bloom gain (src)"),
    preset!("streak", "Horizontal anamorphic highlights (src)"),
    preset!("trails", "Drifting feedback with violet decay (cur, prev)"),
    preset!("grade", "Chromatic dispersion and shadow dithering (src)"),
    preset!(
        "cinema_grade",
        "Dispersion, vignette and shadow dithering (src)"
    ),
];

pub fn lookup(name: &str) -> Result<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name).with_context(|| {
        format!("unknown shader preset `{name}`. Run `sheaf-cli presets` to list presets")
    })
}

pub fn shader_source(base_dir: &Path, path: &str) -> Result<Cow<'static, str>> {
    if let Some(name) = path.strip_prefix(PREFIX) {
        return Ok(Cow::Borrowed(lookup(name)?.source));
    }
    let file = base_dir.join(path);
    Ok(Cow::Owned(std::fs::read_to_string(&file).with_context(
        || format!("read WGSL {}", file.display()),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_resolve_and_reflect_without_scene_files() -> Result<()> {
        for preset in PRESETS {
            let path = format!("{PREFIX}{}", preset.name);
            let source = shader_source(Path::new("missing"), &path)?;
            assert_eq!(source, preset.source);
            let shader = crate::reflect_wgsl(&source, None)?;
            for field in shader.uniform_block.unwrap().fields {
                if field.name != "resolution" {
                    assert!(field.default.is_some(), "{path}: {}", field.name);
                }
            }
        }
        assert!(
            shader_source(Path::new("."), "preset:missing")
                .unwrap_err()
                .to_string()
                .contains("unknown shader preset")
        );
        Ok(())
    }
}
