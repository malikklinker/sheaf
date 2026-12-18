//! Typed shader parameter values, easing functions, and time-varying expressions.

use crate::curve::{FCurve, Track, TrackId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Supported scalar, vector, and color parameter types that map cleanly to WGSL uniforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParamType {
    Float,
    Int,
    Uint,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Color,
}

impl fmt::Display for ParamType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Float => "f32",
            Self::Int => "i32",
            Self::Uint => "u32",
            Self::Bool => "bool",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
            Self::Color => "color",
        };
        f.write_str(name)
    }
}

/// Concrete evaluated value for a shader uniform or composite parameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ParamValue {
    Float(f32),
    Int(i32),
    Uint(u32),
    Bool(bool),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Color([f32; 4]),
}

impl ParamValue {
    pub fn param_type(&self) -> ParamType {
        match self {
            Self::Float(_) => ParamType::Float,
            Self::Int(_) => ParamType::Int,
            Self::Uint(_) => ParamType::Uint,
            Self::Bool(_) => ParamType::Bool,
            Self::Vec2(_) => ParamType::Vec2,
            Self::Vec3(_) => ParamType::Vec3,
            Self::Vec4(_) => ParamType::Vec4,
            Self::Color(_) => ParamType::Color,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }

    /// Linearly interpolates between `self` and `other`.
    /// Discrete types (`Int`, `Uint`, `Bool`) step-hold `self` until `t >= 1.0`.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => Self::Float(lerp_f32(a, b, t)),
            (Self::Vec2(a), Self::Vec2(b)) => Self::Vec2(lerp_arr(a, b, t)),
            (Self::Vec3(a), Self::Vec3(b)) => Self::Vec3(lerp_arr(a, b, t)),
            (Self::Vec4(a), Self::Vec4(b)) => Self::Vec4(lerp_arr(a, b, t)),
            (Self::Color(a), Self::Color(b)) => Self::Color(lerp_arr(a, b, t)),
            (Self::Vec4(a), Self::Color(b)) | (Self::Color(a), Self::Vec4(b)) => {
                Self::Vec4(lerp_arr(a, b, t))
            }
            _ => {
                if t >= 1.0 {
                    other
                } else {
                    self
                }
            }
        }
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Float(v) => write!(f, "{}", fmt_f32(v)),
            Self::Int(v) => write!(f, "{v}"),
            Self::Uint(v) => write!(f, "{v}u"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::Vec2([x, y]) => write!(f, "[{}, {}]", fmt_f32(x), fmt_f32(y)),
            Self::Vec3([x, y, z]) => write!(f, "[{}, {}, {}]", fmt_f32(x), fmt_f32(y), fmt_f32(z)),
            Self::Vec4([x, y, z, w]) | Self::Color([x, y, z, w]) => {
                write!(
                    f,
                    "[{}, {}, {}, {}]",
                    fmt_f32(x),
                    fmt_f32(y),
                    fmt_f32(z),
                    fmt_f32(w)
                )
            }
        }
    }
}

/// Interpolation curves over normalized time `t in [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Easing {
    #[default]
    Linear,
    Smoothstep,
    CubicIn,
    CubicOut,
    CubicInOut,
}

impl Easing {
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::Smoothstep => t * t * (3.0 - 2.0 * t),
            Self::CubicIn => t * t * t,
            Self::CubicOut => 1.0 - (1.0 - t).powi(3),
            Self::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
        }
    }

    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "linear" => Some(Self::Linear),
            "smoothstep" => Some(Self::Smoothstep),
            "cubic_in" => Some(Self::CubicIn),
            "cubic_out" => Some(Self::CubicOut),
            "cubic_in_out" => Some(Self::CubicInOut),
            _ => None,
        }
    }
}

impl fmt::Display for Easing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Linear => "linear",
            Self::Smoothstep => "smoothstep",
            Self::CubicIn => "cubic_in",
            Self::CubicOut => "cubic_out",
            Self::CubicInOut => "cubic_in_out",
        };
        f.write_str(name)
    }
}

/// A timed control point inside a [`ParamExpr::Keyframes`] track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub time: f64,
    pub value: ParamValue,
    /// Easing used when interpolating **into** this keyframe from the previous one.
    pub ease: Easing,
}

/// Time-dependent parameter expression evaluated purely from sample time in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParamExpr {
    Const(ParamValue),
    Anim {
        from: ParamValue,
        to: ParamValue,
        start: f64,
        end: f64,
        ease: Easing,
    },
    Keyframes(Vec<Keyframe>),
    Curve(FCurve),
    Track(TrackId),
}

impl ParamExpr {
    /// Evaluates the parameter expression at `time_seconds` (inline/constant expressions).
    pub fn eval(&self, time_seconds: f64) -> ParamValue {
        match self {
            Self::Const(v) => *v,
            Self::Anim {
                from,
                to,
                start,
                end,
                ease,
            } => {
                if time_seconds <= *start || *end <= *start {
                    if *end <= *start && time_seconds >= *end {
                        return *to;
                    }
                    return *from;
                }
                if time_seconds >= *end {
                    return *to;
                }
                let raw_t = ((time_seconds - *start) / (*end - *start)) as f32;
                from.lerp(*to, ease.apply(raw_t))
            }
            Self::Keyframes(frames) => eval_keyframes(frames, time_seconds),
            Self::Curve(curve) => ParamValue::Float(curve.eval(time_seconds)),
            Self::Track(_) => ParamValue::Float(0.0),
        }
    }

    /// Evaluates the parameter expression at `time_seconds`, resolving [`ParamExpr::Track`].
    pub fn eval_with_tracks(
        &self,
        time_seconds: f64,
        tracks: &BTreeMap<TrackId, Track>,
    ) -> ParamValue {
        match self {
            Self::Track(id) => tracks.get(id).map_or(ParamValue::Float(0.0), |t| {
                ParamValue::Float(t.eval(time_seconds))
            }),
            other => other.eval(time_seconds),
        }
    }

    /// Returns the referenced [`TrackId`] if this parameter is driven by a named track.
    pub fn track_id(&self) -> Option<&TrackId> {
        match self {
            Self::Track(id) => Some(id),
            _ => None,
        }
    }
}

fn eval_keyframes(frames: &[Keyframe], time_seconds: f64) -> ParamValue {
    let Some(first) = frames.first() else {
        return ParamValue::Float(0.0);
    };
    if time_seconds <= first.time || frames.len() == 1 {
        return first.value;
    }
    for pair in frames.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if time_seconds <= b.time {
            if b.time <= a.time {
                return b.value;
            }
            let raw_t = ((time_seconds - a.time) / (b.time - a.time)) as f32;
            return a.value.lerp(b.value, b.ease.apply(raw_t));
        }
    }
    frames.last().map_or(first.value, |last| last.value)
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp_arr<const N: usize>(a: [f32; N], b: [f32; N], t: f32) -> [f32; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = lerp_f32(a[i], b[i], t);
    }
    out
}

fn fmt_f32(v: f32) -> String {
    if v.fract() == 0.0 && v.abs() < 1e9 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anim_clamps_and_eases() {
        let expr = ParamExpr::Anim {
            from: ParamValue::Float(0.0),
            to: ParamValue::Float(10.0),
            start: 2.0,
            end: 6.0,
            ease: Easing::CubicOut,
        };
        assert_eq!(expr.eval(0.0), ParamValue::Float(0.0));
        assert_eq!(expr.eval(2.0), ParamValue::Float(0.0));
        assert_eq!(expr.eval(6.0), ParamValue::Float(10.0));
        assert_eq!(expr.eval(9.0), ParamValue::Float(10.0));

        // At midpoint t = 0.5, cubic_out(0.5) = 1 - 0.5^3 = 0.875 => 8.75.
        let mid = expr.eval(4.0).as_f32().unwrap();
        assert!((mid - 8.75).abs() < 1e-5);
    }

    #[test]
    fn keyframes_interpolate_and_step_discrete_types() {
        let expr = ParamExpr::Keyframes(vec![
            Keyframe {
                time: 0.0,
                value: ParamValue::Vec2([0.0, 1.0]),
                ease: Easing::Linear,
            },
            Keyframe {
                time: 2.0,
                value: ParamValue::Vec2([4.0, 5.0]),
                ease: Easing::Linear,
            },
            Keyframe {
                time: 4.0,
                value: ParamValue::Vec2([4.0, 9.0]),
                ease: Easing::Smoothstep,
            },
        ]);
        assert_eq!(expr.eval(-1.0), ParamValue::Vec2([0.0, 1.0]));
        assert_eq!(expr.eval(1.0), ParamValue::Vec2([2.0, 3.0]));
        assert_eq!(expr.eval(3.0), ParamValue::Vec2([4.0, 7.0]));
        assert_eq!(expr.eval(10.0), ParamValue::Vec2([4.0, 9.0]));

        let discrete = ParamExpr::Anim {
            from: ParamValue::Int(1),
            to: ParamValue::Int(5),
            start: 0.0,
            end: 2.0,
            ease: Easing::Linear,
        };
        assert_eq!(discrete.eval(1.9), ParamValue::Int(1));
        assert_eq!(discrete.eval(2.0), ParamValue::Int(5));
    }
}
