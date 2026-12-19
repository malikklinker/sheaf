//! Naga-powered WGSL shader reflection and exact-offset uniform buffer packing.
//!
//! Parses and validates `.wgsl` source with `naga` so Sheaf can discover:
//! - `@group(0) @binding(N)` 2D textures (wired graph input sockets)
//! - `@group(0) @binding(N)` samplers (auto-bound by the engine)
//! - `@group(0) @binding(N) var<uniform>` struct members with exact WGSL byte offsets
//! - Optional `// @default(...)` and `// @range(min, max)` comments above fields

use serde::Serialize;
use sheaf_graph::{ParamType, ParamValue, Sample};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

/// Errors returned while parsing, validating, or reflecting WGSL shaders.
#[derive(Debug, Error)]
pub enum ReflectError {
    #[error("WGSL parse error:\n{0}")]
    Parse(String),
    #[error("WGSL validation error:\n{0}")]
    Validation(String),
    #[error("{0}")]
    Unsupported(String),
}

/// A 2D sampled texture binding reflected from `@group(g) @binding(b)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReflectedTexture {
    pub name: String,
    pub group: u32,
    pub binding: u32,
}

/// A sampler binding reflected from `@group(g) @binding(b)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReflectedSampler {
    pub name: String,
    pub group: u32,
    pub binding: u32,
    pub comparison: bool,
}

/// One uniform struct field with its exact Naga-computed byte offset and optional comment hints.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReflectedField {
    pub name: String,
    pub ty: ParamType,
    pub offset: u32,
    pub size: u32,
    pub default: Option<ParamValue>,
    pub range: Option<(f32, f32)>,
}

/// A `var<uniform>` struct binding reflected from WGSL.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReflectedUniformBlock {
    pub name: String,
    pub group: u32,
    pub binding: u32,
    pub total_size: u32,
    pub fields: Vec<ReflectedField>,
}

/// A pair of vertices per sample in each independent additive triangle strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Ribbons {
    pub segments: u32,
    pub instances: u32,
}

fn ribbons(source: &str, vertex: bool) -> Result<Option<Ribbons>, ReflectError> {
    let mut result = None;
    for line in source.lines() {
        let Some(args) = line.trim().strip_prefix("// @ribbons") else {
            continue;
        };
        let invalid = || {
            ReflectError::Unsupported(
                concat!(
                    "expected one // @ribbons(segments, instances) with a vertex entry, ",
                    "positive counts and at most 4194304 vertices"
                )
                .into(),
            )
        };
        let (a, b) = args
            .trim()
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .and_then(|s| s.split_once(','))
            .ok_or_else(invalid)?;
        let segments = a.trim().parse::<u32>().map_err(|_| invalid())?;
        let instances = b.trim().parse::<u32>().map_err(|_| invalid())?;
        if !vertex
            || result.is_some()
            || segments == 0
            || instances == 0
            || u64::from(segments) + 1 > 2_097_152 / u64::from(instances)
        {
            return Err(invalid());
        }
        result = Some(Ribbons {
            segments,
            instances,
        });
    }
    Ok(result)
}

/// Complete reflection output for one WGSL shader pass.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReflectedShader {
    pub ribbons: Option<Ribbons>,
    pub has_vertex_entry: bool,
    pub vertex_entry: String,
    pub fragment_entry: String,
    pub textures: Vec<ReflectedTexture>,
    pub samplers: Vec<ReflectedSampler>,
    pub uniform_block: Option<ReflectedUniformBlock>,
}

/// Parses and validates `source` with Naga, extracting entry points, bindings, and uniform layout.
pub fn reflect_wgsl(
    source: &str,
    requested_entry: Option<&str>,
) -> Result<ReflectedShader, ReflectError> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|err| ReflectError::Parse(err.emit_to_string(source)))?;

    let _info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|err| ReflectError::Validation(err.emit_to_string(source)))?;

    let mut vertex_entry = None;
    let mut fragment_entries = Vec::new();

    for ep in &module.entry_points {
        match ep.stage {
            naga::ShaderStage::Vertex => {
                if vertex_entry.is_none() {
                    vertex_entry = Some(ep.name.clone());
                }
            }
            naga::ShaderStage::Fragment => {
                fragment_entries.push(ep.name.clone());
            }
            _ => {}
        }
    }

    let fragment_entry = if let Some(req) = requested_entry {
        if fragment_entries.iter().any(|e| e == req) {
            req.to_string()
        } else {
            return Err(ReflectError::Unsupported(format!(
                "requested fragment entry point `{req}` not found (found: {fragment_entries:?})"
            )));
        }
    } else if fragment_entries.iter().any(|e| e == "fs_main") {
        "fs_main".to_string()
    } else if fragment_entries.len() == 1 {
        fragment_entries.remove(0)
    } else {
        return Err(ReflectError::Unsupported(format!(
            "expected `fs_main` or a single @fragment entry point, found {fragment_entries:?}"
        )));
    };

    let field_annotations = parse_field_annotations(source);

    let mut textures = Vec::new();
    let mut samplers = Vec::new();
    let mut uniform_block = None;

    for (_, global) in module.global_variables.iter() {
        let Some(rb) = global.binding else {
            continue;
        };
        if rb.group != 0 {
            return Err(ReflectError::Unsupported(format!(
                "binding `{}` uses @group({}); Phase 1 supports @group(0) only",
                global.name.as_deref().unwrap_or("<unnamed>"),
                rb.group
            )));
        }

        let var_name = global
            .name
            .clone()
            .unwrap_or_else(|| format!("binding_{}", rb.binding));
        let ty = &module.types[global.ty];

        match &ty.inner {
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: false,
                class: naga::ImageClass::Sampled { multi: false, .. },
            } => {
                textures.push(ReflectedTexture {
                    name: var_name,
                    group: rb.group,
                    binding: rb.binding,
                });
            }
            naga::TypeInner::Sampler { comparison } => {
                samplers.push(ReflectedSampler {
                    name: var_name,
                    group: rb.group,
                    binding: rb.binding,
                    comparison: *comparison,
                });
            }
            naga::TypeInner::Struct { members, span }
                if global.space == naga::AddressSpace::Uniform =>
            {
                if uniform_block.is_some() {
                    return Err(ReflectError::Unsupported(
                        "Phase 1 supports at most one var<uniform> struct per shader".to_string(),
                    ));
                }
                let struct_name = ty.name.as_deref().unwrap_or("");
                let fields =
                    reflect_struct_members(&module, struct_name, members, &field_annotations)?;
                uniform_block = Some(ReflectedUniformBlock {
                    name: var_name,
                    group: rb.group,
                    binding: rb.binding,
                    total_size: *span,
                    fields,
                });
            }
            other => {
                return Err(ReflectError::Unsupported(format!(
                    "unsupported resource binding `{var_name}` at @group({}) @binding({}): {other:?}",
                    rb.group, rb.binding
                )));
            }
        }
    }

    textures.sort_by_key(|t| t.binding);
    samplers.sort_by_key(|s| s.binding);

    let has_vertex_entry = vertex_entry.is_some();
    let vertex_entry = vertex_entry.unwrap_or_else(|| "vs_fullscreen".to_string());

    Ok(ReflectedShader {
        ribbons: ribbons(source, has_vertex_entry)?,
        has_vertex_entry,
        vertex_entry,
        fragment_entry,
        textures,
        samplers,
        uniform_block,
    })
}

/// Packs evaluated parameters and built-ins (`time`, `frame`, `resolution`) into a raw
/// little-endian byte buffer matching the exact WGSL uniform struct `total_size` and member offsets.
pub fn pack_uniforms(
    block: &ReflectedUniformBlock,
    params: &BTreeMap<String, ParamValue>,
    sample: Sample,
    resolution: [u32; 2],
) -> Vec<u8> {
    let mut buf = vec![0u8; block.total_size as usize];

    for field in &block.fields {
        let value = if let Some(explicit) = params.get(&field.name) {
            *explicit
        } else if let Some(builtin) = builtin_value(&field.name, field.ty, sample, resolution) {
            builtin
        } else if let Some(default) = field.default {
            default
        } else {
            zero_value(field.ty)
        };

        write_value(&mut buf, field.offset as usize, field.ty, value);
    }

    buf
}

fn reflect_struct_members(
    module: &naga::Module,
    struct_name: &str,
    members: &[naga::StructMember],
    annotations: &HashMap<(String, String), FieldAnnotations>,
) -> Result<Vec<ReflectedField>, ReflectError> {
    let mut fields = Vec::with_capacity(members.len());
    for member in members {
        let name = member.name.clone().ok_or_else(|| {
            ReflectError::Unsupported("unnamed uniform struct member".to_string())
        })?;
        let (param_ty, size) = map_naga_type(&module.types[member.ty].inner, &name)?;
        let ann = annotations
            .get(&(struct_name.to_string(), name.clone()))
            .or_else(|| annotations.get(&(String::new(), name.clone())));

        fields.push(ReflectedField {
            name,
            ty: param_ty,
            offset: member.offset,
            size,
            default: ann.and_then(|a| a.default),
            range: ann.and_then(|a| a.range),
        });
    }
    Ok(fields)
}

fn map_naga_type(
    inner: &naga::TypeInner,
    field_name: &str,
) -> Result<(ParamType, u32), ReflectError> {
    match inner {
        naga::TypeInner::Scalar(scalar) => match (scalar.kind, scalar.width) {
            (naga::ScalarKind::Float, 4) => Ok((ParamType::Float, 4)),
            (naga::ScalarKind::Sint, 4) => Ok((ParamType::Int, 4)),
            (naga::ScalarKind::Uint, 4) => Ok((ParamType::Uint, 4)),
            (naga::ScalarKind::Bool, _) => Ok((ParamType::Bool, 4)),
            _ => Err(ReflectError::Unsupported(format!(
                "unsupported scalar uniform field `{field_name}`: {scalar:?}"
            ))),
        },
        naga::TypeInner::Vector { size, scalar }
            if scalar.kind == naga::ScalarKind::Float && scalar.width == 4 =>
        {
            match size {
                naga::VectorSize::Bi => Ok((ParamType::Vec2, 8)),
                naga::VectorSize::Tri => Ok((ParamType::Vec3, 12)),
                naga::VectorSize::Quad => Ok((ParamType::Vec4, 16)),
            }
        }
        other => Err(ReflectError::Unsupported(format!(
            "unsupported uniform type for `{field_name}`: {other:?}"
        ))),
    }
}

fn builtin_value(
    name: &str,
    ty: ParamType,
    sample: Sample,
    resolution: [u32; 2],
) -> Option<ParamValue> {
    match (name, ty) {
        ("time", ParamType::Float) => Some(ParamValue::Float(sample.seconds() as f32)),
        ("frame", ParamType::Uint) => Some(ParamValue::Uint(sample.frame as u32)),
        ("frame", ParamType::Int) => Some(ParamValue::Int(sample.frame as i32)),
        ("frame", ParamType::Float) => Some(ParamValue::Float(sample.frame as f32)),
        ("resolution", ParamType::Vec2) => Some(ParamValue::Vec2([
            resolution[0] as f32,
            resolution[1] as f32,
        ])),
        _ => None,
    }
}

fn zero_value(ty: ParamType) -> ParamValue {
    match ty {
        ParamType::Float => ParamValue::Float(0.0),
        ParamType::Int => ParamValue::Int(0),
        ParamType::Uint => ParamValue::Uint(0),
        ParamType::Bool => ParamValue::Bool(false),
        ParamType::Vec2 => ParamValue::Vec2([0.0; 2]),
        ParamType::Vec3 => ParamValue::Vec3([0.0; 3]),
        ParamType::Vec4 => ParamValue::Vec4([0.0; 4]),
        ParamType::Color => ParamValue::Color([0.0; 4]),
    }
}

fn write_value(buf: &mut [u8], offset: usize, ty: ParamType, value: ParamValue) {
    match (ty, value) {
        (ParamType::Float, ParamValue::Float(v)) => write_f32s(buf, offset, &[v]),
        (ParamType::Int, ParamValue::Int(v)) => {
            buf[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
        }
        (ParamType::Int, ParamValue::Float(v)) => {
            buf[offset..offset + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
        (ParamType::Uint, ParamValue::Uint(v)) => {
            buf[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
        }
        (ParamType::Uint, ParamValue::Float(v)) => {
            buf[offset..offset + 4].copy_from_slice(&(v.max(0.0) as u32).to_le_bytes());
        }
        (ParamType::Bool, ParamValue::Bool(v)) => {
            let word: u32 = if v { 1 } else { 0 };
            buf[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        (ParamType::Vec2, ParamValue::Vec2(v)) => write_f32s(buf, offset, &v),
        (ParamType::Vec3, ParamValue::Vec3(v)) => write_f32s(buf, offset, &v),
        (ParamType::Vec4, ParamValue::Vec4(v))
        | (ParamType::Vec4, ParamValue::Color(v))
        | (ParamType::Color, ParamValue::Color(v))
        | (ParamType::Color, ParamValue::Vec4(v)) => write_f32s(buf, offset, &v),
        _ => {}
    }
}

fn write_f32s(buf: &mut [u8], offset: usize, values: &[f32]) {
    for (idx, val) in values.iter().enumerate() {
        let start = offset + idx * 4;
        if start + 4 <= buf.len() {
            buf[start..start + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
}

#[derive(Default, Clone)]
struct FieldAnnotations {
    default: Option<ParamValue>,
    range: Option<(f32, f32)>,
}

/// Scans WGSL `struct <Name> { ... }` blocks for `// @default(...)` and `// @range(min, max)`
/// comments immediately preceding field declarations.
fn parse_field_annotations(source: &str) -> HashMap<(String, String), FieldAnnotations> {
    let mut out = HashMap::new();
    let mut current_struct: Option<String> = None;
    let mut brace_depth = 0usize;
    let mut pending = FieldAnnotations::default();

    for raw_line in source.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("//") {
            let comment = rest.trim();
            if let Some(arg) = extract_paren_arg(comment, "@default")
                && let Some(val) = parse_annotation_value(arg)
            {
                pending.default = Some(val);
            }
            if let Some(arg) = extract_paren_arg(comment, "@range") {
                let parts: Vec<_> = arg.split(',').collect();
                if parts.len() == 2
                    && let (Ok(lo), Ok(hi)) = (
                        parts[0].trim().parse::<f32>(),
                        parts[1].trim().parse::<f32>(),
                    )
                {
                    pending.range = Some((lo, hi));
                }
            }
            continue;
        }

        if current_struct.is_none() {
            if let Some(after_struct) = line.strip_prefix("struct ") {
                let name: String = after_struct
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && line.contains('{') {
                    current_struct = Some(name);
                    brace_depth = 1;
                }
            }
            pending = FieldAnnotations::default();
            continue;
        }

        if let Some(struct_name) = &current_struct {
            if line.contains('}') {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    current_struct = None;
                }
                pending = FieldAnnotations::default();
                continue;
            }
            if let Some((field_part, _)) = line.split_once(':') {
                let field_name = field_part.trim().to_string();
                if !field_name.is_empty() && (pending.default.is_some() || pending.range.is_some())
                {
                    out.insert((struct_name.clone(), field_name), pending.clone());
                }
            }
            pending = FieldAnnotations::default();
        }
    }

    out
}

fn extract_paren_arg<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let idx = text.find(tag)?;
    let after = text[idx + tag.len()..].trim_start();
    let after = after.strip_prefix('(')?;
    let end = after.find(')')?;
    Some(after[..end].trim())
}

fn parse_annotation_value(arg: &str) -> Option<ParamValue> {
    if arg == "true" {
        return Some(ParamValue::Bool(true));
    }
    if arg == "false" {
        return Some(ParamValue::Bool(false));
    }
    if let Some(stripped) = arg.strip_suffix('u')
        && let Ok(v) = stripped.trim().parse::<u32>()
    {
        return Some(ParamValue::Uint(v));
    }
    if arg.contains(',') {
        let nums: Option<Vec<f32>> = arg
            .split(',')
            .map(|p| p.trim().parse::<f32>().ok())
            .collect();
        let nums = nums?;
        return match nums.as_slice() {
            [a, b] => Some(ParamValue::Vec2([*a, *b])),
            [a, b, c] => Some(ParamValue::Vec3([*a, *b, *c])),
            [a, b, c, d] => Some(ParamValue::Vec4([*a, *b, *c, *d])),
            _ => None,
        };
    }
    arg.parse::<f32>().ok().map(ParamValue::Float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sheaf_graph::FrameRate;

    const TEST_WGSL: &str = r#"
struct Params {
    time: f32,
    // WGSL forces vec3<f32> to 16-byte alignment (offset 16, leaving 12 bytes padding after time!)
    // @default(1.0, 2.0, 3.0)
    tint: vec3<f32>,
    // @default(18.0)
    // @range(2.0, 40.0)
    freq: f32,
    resolution: vec2<f32>,
    mode: u32,
    tint_alpha: vec4<f32>,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: Params;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let base = textureSample(src, samp, uv);
    return vec4<f32>(base.rgb * params.tint + vec3<f32>(params.time * 0.0 + params.freq * 0.0 + params.resolution.x * 0.0 + f32(params.mode)), params.tint_alpha.a);
}
"#;

    #[test]
    fn reflects_bindings_wgsl_alignment_and_comment_metadata() {
        let reflected = reflect_wgsl(TEST_WGSL, None).unwrap();
        assert!(!reflected.has_vertex_entry);
        assert_eq!(reflected.fragment_entry, "fs_main");
        assert_eq!(reflected.textures.len(), 1);
        assert_eq!(reflected.textures[0].name, "src");
        assert_eq!(reflected.samplers.len(), 1);
        assert_eq!(reflected.samplers[0].name, "samp");

        let block = reflected.uniform_block.as_ref().unwrap();
        assert_eq!(block.binding, 2);
        // time@0 (4) -> pad 12 -> tint@16 (12) -> freq@28 (4) -> resolution@32 (8) -> mode@40 (4) -> pad 4 -> tint_alpha@48 (16) => 64
        assert_eq!(block.total_size, 64);

        let by_name: HashMap<_, _> = block.fields.iter().map(|f| (f.name.as_str(), f)).collect();
        assert_eq!(by_name["time"].offset, 0);
        assert_eq!(by_name["tint"].offset, 16);
        assert_eq!(
            by_name["tint"].default,
            Some(ParamValue::Vec3([1.0, 2.0, 3.0]))
        );
        assert_eq!(by_name["freq"].offset, 28);
        assert_eq!(by_name["freq"].range, Some((2.0, 40.0)));
        assert_eq!(by_name["resolution"].offset, 32);
        assert_eq!(by_name["mode"].offset, 40);
        assert_eq!(by_name["tint_alpha"].offset, 48);

        let mut params = BTreeMap::new();
        params.insert("mode".to_string(), ParamValue::Uint(7));
        let sample = FrameRate::default().sample(30); // 0.5s
        let bytes = pack_uniforms(block, &params, sample, [1280, 720]);
        assert_eq!(bytes.len(), 64);

        let time_val = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let tint_x = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let freq_val = f32::from_le_bytes(bytes[28..32].try_into().unwrap());
        let res_w = f32::from_le_bytes(bytes[32..36].try_into().unwrap());
        let mode_val = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert!((time_val - 0.5).abs() < 1e-6);
        assert_eq!(tint_x, 1.0);
        assert_eq!(freq_val, 18.0);
        assert_eq!(res_w, 1280.0);
        assert_eq!(mode_val, 7);
    }

    #[test]
    fn invalid_wgsl_returns_clean_diagnostic() {
        let bad = "@fragment fn fs_main() -> @location(0) vec4<f32> { return broken_ident; }";
        let err = reflect_wgsl(bad, None).unwrap_err();
        assert!(matches!(
            err,
            ReflectError::Parse(_) | ReflectError::Validation(_)
        ));
    }
}

#[test]
fn ribbon_draw_limits() {
    assert!(ribbons("// @ribbons(512, 96)", true).unwrap().is_some());
    assert!(ribbons("// @ribbons(512, 96)", false).is_err());
    for args in [
        "0,1",
        "1,0",
        "4294967295,1",
        "2,3,4",
        "1,2)\n// @ribbons(1,2",
    ] {
        assert!(ribbons(&format!("// @ribbons({args})"), true).is_err());
    }
    assert_eq!(ribbons("// ordinary shader", false).unwrap(), None);
}
