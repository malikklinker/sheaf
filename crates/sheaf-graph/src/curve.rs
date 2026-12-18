//! Blender-style Bézier F-curves and baked sampled tracks for deterministic animation.

use crate::param::{Easing, ParamExpr};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Stable identifier for a time-varying scalar [`Track`] inside a [`Graph`](crate::ir::Graph).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrackId(pub String);

impl TrackId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TrackId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for TrackId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

/// Segment interpolation rule starting at a [`CurveKey`] toward the next keyframe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    #[default]
    Bezier,
    Linear,
    Hold,
}

impl Interp {
    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "bezier" => Some(Self::Bezier),
            "linear" => Some(Self::Linear),
            "hold" => Some(Self::Hold),
            _ => None,
        }
    }
}

impl fmt::Display for Interp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Bezier => "bezier",
            Self::Linear => "linear",
            Self::Hold => "hold",
        };
        f.write_str(s)
    }
}

/// Blender-style tangent handle behavior on a Bézier [`CurveKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleMode {
    /// Fritsch-Carlson monotonic smooth tangents across neighbors (`C^1`, zero overshoot).
    #[default]
    Auto,
    /// Straight chord tangents toward adjacent keyframes (`dt = ±seg/3`, `dv = ±dv/3`).
    Vector,
    /// Smooth collinear user-sculpted handles (dragging one mirrors the opposite angle).
    Aligned,
    /// Independent left and right tangent handles for cusps and sharp bounces.
    Free,
    /// Horizontal zero-slope ease-in handle (`dt_in = -0.42*prev`, `dv = 0`).
    EaseIn,
    /// Horizontal zero-slope ease-out handle (`dt_out = 0.42*next`, `dv = 0`).
    EaseOut,
    /// Smooth horizontal ease on both incoming and outgoing sides.
    EaseInOut,
}

impl HandleMode {
    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Self::Auto),
            "vector" => Some(Self::Vector),
            "aligned" => Some(Self::Aligned),
            "free" => Some(Self::Free),
            "ease_in" => Some(Self::EaseIn),
            "ease_out" => Some(Self::EaseOut),
            "ease_in_out" => Some(Self::EaseInOut),
            _ => None,
        }
    }
}

impl fmt::Display for HandleMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Auto => "auto",
            Self::Vector => "vector",
            Self::Aligned => "aligned",
            Self::Free => "free",
            Self::EaseIn => "ease_in",
            Self::EaseOut => "ease_out",
            Self::EaseInOut => "ease_in_out",
        };
        f.write_str(s)
    }
}

/// One control point on a Blender-style [`FCurve`].
///
/// Handle offsets `[dt, dv]` are stored relative to `(self.time, self.value)`:
/// `in_handle[0] <= 0.0` (pointing left) and `out_handle[0] >= 0.0` (pointing right).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveKey {
    pub time: f64,
    pub value: f32,
    #[serde(default)]
    pub interp: Interp,
    #[serde(default)]
    pub handle_mode: HandleMode,
    #[serde(default)]
    pub in_handle: [f32; 2],
    #[serde(default)]
    pub out_handle: [f32; 2],
}

impl CurveKey {
    pub fn new(time: f64, value: f32) -> Self {
        Self {
            time,
            value,
            interp: Interp::Bezier,
            handle_mode: HandleMode::Auto,
            in_handle: [-0.2, 0.0],
            out_handle: [0.2, 0.0],
        }
    }
}

/// Monotonic 2D cubic Bézier function curve (`time -> f32`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FCurve {
    pub keys: Vec<CurveKey>,
}

impl FCurve {
    pub fn new(mut keys: Vec<CurveKey>) -> Self {
        keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        Self { keys }
    }

    pub fn sort(&mut self) {
        self.keys.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Converts a legacy [`ParamExpr`] (`Const`, `Anim`, `Keyframes`) into an editable [`FCurve`].
    pub fn from_param_expr(expr: &ParamExpr) -> Option<Self> {
        match expr {
            ParamExpr::Curve(c) => Some(c.clone()),
            ParamExpr::Const(v) => v.as_f32().map(|x| Self::new(vec![CurveKey::new(0.0, x)])),
            ParamExpr::Anim {
                from,
                to,
                start,
                end,
                ease,
            } => {
                let a = from.as_f32()?;
                let b = to.as_f32()?;
                let dt = (*end - *start).max(1e-4) as f32;
                let (k0, k1) = match ease {
                    Easing::Linear => {
                        let mut p0 = CurveKey::new(*start, a);
                        p0.interp = Interp::Linear;
                        p0.handle_mode = HandleMode::Vector;
                        let mut p1 = CurveKey::new(*end, b);
                        p1.handle_mode = HandleMode::Vector;
                        (p0, p1)
                    }
                    Easing::Smoothstep => {
                        let mut p0 = CurveKey::new(*start, a);
                        p0.handle_mode = HandleMode::EaseInOut;
                        let mut p1 = CurveKey::new(*end, b);
                        p1.handle_mode = HandleMode::EaseInOut;
                        (p0, p1)
                    }
                    Easing::CubicIn => {
                        let mut p0 = CurveKey::new(*start, a);
                        p0.handle_mode = HandleMode::Aligned;
                        p0.out_handle = [0.32 * dt, 0.0];
                        let mut p1 = CurveKey::new(*end, b);
                        p1.handle_mode = HandleMode::Free;
                        p1.in_handle = [-0.67 * dt, -0.95 * (b - a)];
                        (p0, p1)
                    }
                    Easing::CubicOut => {
                        let mut p0 = CurveKey::new(*start, a);
                        p0.handle_mode = HandleMode::Free;
                        p0.out_handle = [0.67 * dt, 0.95 * (b - a)];
                        let mut p1 = CurveKey::new(*end, b);
                        p1.handle_mode = HandleMode::Aligned;
                        p1.in_handle = [-0.32 * dt, 0.0];
                        (p0, p1)
                    }
                    Easing::CubicInOut => {
                        let mut p0 = CurveKey::new(*start, a);
                        p0.handle_mode = HandleMode::Aligned;
                        p0.out_handle = [0.65 * dt, 0.0];
                        let mut p1 = CurveKey::new(*end, b);
                        p1.handle_mode = HandleMode::Aligned;
                        p1.in_handle = [-0.65 * dt, 0.0];
                        (p0, p1)
                    }
                };
                Some(Self::new(vec![k0, k1]))
            }
            ParamExpr::Keyframes(frames) => {
                let mut out = Vec::with_capacity(frames.len());
                for kf in frames {
                    let v = kf.value.as_f32()?;
                    let mut key = CurveKey::new(kf.time, v);
                    key.handle_mode = match kf.ease {
                        Easing::Linear => {
                            key.interp = Interp::Linear;
                            HandleMode::Vector
                        }
                        Easing::CubicIn => HandleMode::EaseIn,
                        Easing::CubicOut => HandleMode::EaseOut,
                        Easing::Smoothstep | Easing::CubicInOut => HandleMode::EaseInOut,
                    };
                    out.push(key);
                }
                Some(Self::new(out))
            }
            ParamExpr::Track(_) => None,
        }
    }

    /// Computes resolved monotonic `(in_handle, out_handle)` relative offsets for key `idx`.
    ///
    /// Guarantees `in_handle[0] in [-prev_dt, 0.0]` and `out_handle[0] in [0.0, next_dt]`
    /// so `x(u)` on every Bézier segment stays strictly non-decreasing.
    pub fn effective_handles(&self, idx: usize) -> ([f32; 2], [f32; 2]) {
        let Some(k) = self.keys.get(idx) else {
            return ([0.0, 0.0], [0.0, 0.0]);
        };
        let prev = idx.checked_sub(1).and_then(|i| self.keys.get(i));
        let next = self.keys.get(idx + 1);

        let prev_dt = prev.map_or(0.5, |p| (k.time - p.time).max(1e-5) as f32);
        let next_dt = next.map_or(0.5, |n| (n.time - k.time).max(1e-5) as f32);
        let prev_dv = prev.map_or(0.0, |p| k.value - p.value);
        let next_dv = next.map_or(0.0, |n| n.value - k.value);

        let (raw_in, raw_out) = match k.handle_mode {
            HandleMode::Auto => {
                // Fritsch-Carlson monotonic slope: flat at extrema, harmonic mean otherwise.
                let slope = match (prev, next) {
                    (Some(_), Some(_)) => {
                        let m0 = prev_dv / prev_dt;
                        let m1 = next_dv / next_dt;
                        if m0 * m1 <= 0.0 {
                            0.0
                        } else {
                            let w1 = 2.0 * next_dt + prev_dt;
                            let w2 = next_dt + 2.0 * prev_dt;
                            (w1 + w2) / (w1 / m0 + w2 / m1)
                        }
                    }
                    _ => 0.0,
                };
                let dt_in = -prev_dt / 3.0;
                let dt_out = next_dt / 3.0;
                ([dt_in, slope * dt_in], [dt_out, slope * dt_out])
            }
            HandleMode::Vector => (
                [-prev_dt / 3.0, -prev_dv / 3.0],
                [next_dt / 3.0, next_dv / 3.0],
            ),
            HandleMode::EaseIn | HandleMode::EaseOut | HandleMode::EaseInOut => {
                ([-0.42 * prev_dt, 0.0], [0.42 * next_dt, 0.0])
            }
            HandleMode::Aligned | HandleMode::Free => (k.in_handle, k.out_handle),
        };

        let clamped_in = [raw_in[0].clamp(-prev_dt, 0.0), raw_in[1]];
        let clamped_out = [raw_out[0].clamp(0.0, next_dt), raw_out[1]];
        (clamped_in, clamped_out)
    }

    /// Evaluates the curve cleanly at any `time` in seconds.
    pub fn eval(&self, time: f64) -> f32 {
        let Some(first) = self.keys.first() else {
            return 0.0;
        };
        if time <= first.time || self.keys.len() == 1 {
            return first.value;
        }
        for i in 0..(self.keys.len() - 1) {
            let a = &self.keys[i];
            let b = &self.keys[i + 1];
            if time <= b.time {
                if b.time <= a.time {
                    return b.value;
                }
                if (time - b.time).abs() <= 1e-12 {
                    return b.value;
                }
                match a.interp {
                    Interp::Hold => return a.value,
                    Interp::Linear => {
                        let u = ((time - a.time) / (b.time - a.time)).clamp(0.0, 1.0) as f32;
                        return a.value + (b.value - a.value) * u;
                    }
                    Interp::Bezier => {
                        let (_, out_a) = self.effective_handles(i);
                        let (in_b, _) = self.effective_handles(i + 1);
                        let p0x = a.time;
                        let p0y = f64::from(a.value);
                        let p1x = (a.time + f64::from(out_a[0])).clamp(a.time, b.time);
                        let p1y = f64::from(a.value + out_a[1]);
                        let p2x = (b.time + f64::from(in_b[0])).clamp(a.time, b.time);
                        let p2y = f64::from(b.value + in_b[1]);
                        let p3x = b.time;
                        let p3y = f64::from(b.value);
                        return eval_cubic_bezier_2d(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, time);
                    }
                }
            }
        }
        self.keys.last().map_or(first.value, |last| last.value)
    }

    /// Inserts a key or updates an existing key within `snap_tol` seconds. Returns key index.
    pub fn upsert_key(&mut self, time: f64, value: f32, snap_tol: f64) -> usize {
        let time = time.max(0.0);
        if let Some((idx, _)) = self
            .keys
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a.time - time).abs().total_cmp(&(b.time - time).abs()))
            && (self.keys[idx].time - time).abs() <= snap_tol
        {
            self.keys[idx].value = value;
            return idx;
        }
        self.keys.push(CurveKey::new(time, value));
        self.sort();
        self.keys
            .iter()
            .position(|k| (k.time - time).abs() <= 1e-9)
            .unwrap_or(0)
    }

    /// Moves key `idx` to `(new_time, new_value)` cleanly without merging unless overlapping.
    pub fn move_key(&mut self, idx: usize, new_time: f64, new_value: f32) -> usize {
        if idx >= self.keys.len() {
            return 0;
        }
        let target_t = new_time.max(0.0);
        self.keys[idx].time = target_t;
        self.keys[idx].value = new_value;
        self.sort();
        self.keys
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.time - target_t)
                    .abs()
                    .total_cmp(&(b.time - target_t).abs())
            })
            .map_or(0, |(i, _)| i)
    }

    /// Removes key `idx` if more than one keyframe remains. Returns `true` if removed.
    pub fn remove_key(&mut self, idx: usize) -> bool {
        if self.keys.len() <= 1 || idx >= self.keys.len() {
            return false;
        }
        self.keys.remove(idx);
        true
    }

    /// Updates a Bézier handle offset `(dt, dv)` on key `idx`, promoting presets to `Aligned`
    /// and mirroring the opposite handle collinearly when `Aligned`.
    pub fn set_handle(&mut self, idx: usize, is_out: bool, dt: f32, dv: f32) {
        let Some((cur_in, cur_out)) = (idx < self.keys.len()).then(|| self.effective_handles(idx))
        else {
            return;
        };

        let prev_dt = idx
            .checked_sub(1)
            .and_then(|i| self.keys.get(i))
            .map_or(0.5, |p| (self.keys[idx].time - p.time).max(1e-4) as f32);
        let next_dt = self
            .keys
            .get(idx + 1)
            .map_or(0.5, |n| (n.time - self.keys[idx].time).max(1e-4) as f32);

        let key = &mut self.keys[idx];
        if !matches!(key.handle_mode, HandleMode::Aligned | HandleMode::Free) {
            key.in_handle = cur_in;
            key.out_handle = cur_out;
            key.handle_mode = HandleMode::Aligned;
        }

        if is_out {
            key.out_handle = [dt.clamp(0.01, next_dt), dv];
            if key.handle_mode == HandleMode::Aligned {
                let opp_len = (key.in_handle[0] * key.in_handle[0]
                    + key.in_handle[1] * key.in_handle[1])
                    .sqrt()
                    .max(0.05);
                let out_len = (key.out_handle[0] * key.out_handle[0]
                    + key.out_handle[1] * key.out_handle[1])
                    .sqrt()
                    .max(1e-4);
                let scale = opp_len / out_len;
                key.in_handle = [
                    (-key.out_handle[0] * scale).clamp(-prev_dt, -0.005),
                    -key.out_handle[1] * scale,
                ];
            }
        } else {
            key.in_handle = [dt.clamp(-prev_dt, -0.01), dv];
            if key.handle_mode == HandleMode::Aligned {
                let opp_len = (key.out_handle[0] * key.out_handle[0]
                    + key.out_handle[1] * key.out_handle[1])
                    .sqrt()
                    .max(0.05);
                let in_len = (key.in_handle[0] * key.in_handle[0]
                    + key.in_handle[1] * key.in_handle[1])
                    .sqrt()
                    .max(1e-4);
                let scale = opp_len / in_len;
                key.out_handle = [
                    (-key.in_handle[0] * scale).clamp(0.005, next_dt),
                    -key.in_handle[1] * scale,
                ];
            }
        }
    }

    /// Computes conservative `(min, max)` bounds over `[0, duration]`.
    pub fn value_bounds(&self, duration: f64) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for k in &self.keys {
            lo = lo.min(k.value);
            hi = hi.max(k.value);
        }
        let samples = 64;
        for i in 0..=samples {
            let t = duration * (i as f64 / samples as f64);
            let v = self.eval(t);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else if (hi - lo).abs() < 1e-4 {
            let pad = lo.abs().max(1.0) * 0.25;
            (lo - pad, hi + pad)
        } else {
            (lo, hi)
        }
    }
}

/// Evaluates `y(x^-1(target_x))` along a monotonic 2D cubic Bézier using Newton-Raphson + bisection.
#[allow(clippy::too_many_arguments)]
fn eval_cubic_bezier_2d(
    p0x: f64,
    p0y: f64,
    p1x: f64,
    p1y: f64,
    p2x: f64,
    p2y: f64,
    p3x: f64,
    p3y: f64,
    target_x: f64,
) -> f32 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = ((target_x - p0x) / (p3x - p0x).max(1e-9)).clamp(0.0, 1.0);

    for _ in 0..8 {
        let (x, dx) = cubic_val_deriv(p0x, p1x, p2x, p3x, u);
        let err = x - target_x;
        if err.abs() < 1e-9 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        if dx.abs() > 1e-8 {
            let next = u - err / dx;
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        } else {
            u = 0.5 * (lo + hi);
        }
    }

    let (y, _) = cubic_val_deriv(p0y, p1y, p2y, p3y, u);
    y as f32
}

#[inline]
fn cubic_val_deriv(p0: f64, p1: f64, p2: f64, p3: f64, u: f64) -> (f64, f64) {
    let v = 1.0 - u;
    let v2 = v * v;
    let u2 = u * u;
    let val = v2 * v * p0 + 3.0 * v2 * u * p1 + 3.0 * v * u2 * p2 + u2 * u * p3;
    let deriv = 3.0 * v2 * (p1 - p0) + 6.0 * v * u * (p2 - p1) + 3.0 * u2 * (p3 - p2);
    (val, deriv)
}

/// Dense LUT track baked from Python math, ODE solvers, or audio analysis (`O(1)` scrubbing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledTrack {
    #[serde(default)]
    pub start: f64,
    pub fps: f64,
    pub values: Vec<f32>,
}

impl SampledTrack {
    pub fn eval(&self, time: f64) -> f32 {
        let Some(&first) = self.values.first() else {
            return 0.0;
        };
        if self.values.len() == 1 || !self.fps.is_finite() || self.fps <= 0.0 {
            return first;
        }
        let pos = (time - self.start) * self.fps;
        if pos <= 0.0 {
            return first;
        }
        let last_idx = self.values.len() - 1;
        if pos >= last_idx as f64 {
            return self.values[last_idx];
        }
        let i = pos.floor() as usize;
        let frac = (pos - i as f64) as f32;
        let a = self.values[i];
        let b = self.values[(i + 1).min(last_idx)];
        a + (b - a) * frac
    }

    pub fn value_bounds(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.values {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else if (hi - lo).abs() < 1e-4 {
            let pad = lo.abs().max(1.0) * 0.25;
            (lo - pad, hi + pad)
        } else {
            (lo, hi)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TrackKind {
    Curve(FCurve),
    Sampled(SampledTrack),
}

/// First-class named animation data source evaluated in CPU memory before rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: TrackId,
    #[serde(flatten)]
    pub kind: TrackKind,
}

impl Track {
    pub fn eval(&self, time: f64) -> f32 {
        match &self.kind {
            TrackKind::Curve(c) => c.eval(time),
            TrackKind::Sampled(s) => s.eval(time),
        }
    }

    pub fn value_bounds(&self, duration: f64) -> (f32, f32) {
        match &self.kind {
            TrackKind::Curve(c) => c.value_bounds(duration),
            TrackKind::Sampled(s) => s.value_bounds(),
        }
    }
}

/// Sidecar `.tracks.json` store persisted by `sheaf-studio` and loaded by `python/sheaf.py` + CLI.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TrackStore {
    #[serde(default)]
    pub tracks: BTreeMap<TrackId, Track>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_handles_stay_monotonic_and_hit_keys_exactly() {
        let curve = FCurve::new(vec![
            CurveKey::new(0.0, 0.0),
            CurveKey::new(2.0, 1.0),
            CurveKey::new(4.0, 1.0),
            CurveKey::new(6.0, 0.2),
        ]);
        assert!((curve.eval(-1.0) - 0.0).abs() < 1e-6);
        assert!((curve.eval(0.0) - 0.0).abs() < 1e-6);
        assert!((curve.eval(2.0) - 1.0).abs() < 1e-6);
        assert!((curve.eval(3.0) - 1.0).abs() < 1e-4);
        assert!((curve.eval(6.0) - 0.2).abs() < 1e-6);
        assert!((curve.eval(9.0) - 0.2).abs() < 1e-6);

        // Rising segment 0..2 must stay strictly monotonic in [0, 1]
        let mut prev = -0.01;
        for step in 0..=40 {
            let t = 2.0 * (step as f64 / 40.0);
            let v = curve.eval(t);
            assert!(v >= prev - 1e-6 && v <= 1.0 + 1e-5, "v={v} at t={t}");
            prev = v;
        }
    }

    #[test]
    fn hold_steps_without_blending() {
        let mut k0 = CurveKey::new(0.0, 0.0);
        k0.interp = Interp::Hold;
        let k1 = CurveKey::new(2.0, 1.0);
        let curve = FCurve::new(vec![k0, k1]);
        assert_eq!(curve.eval(0.0), 0.0);
        assert_eq!(curve.eval(1.999), 0.0);
        assert_eq!(curve.eval(2.0), 1.0);
    }

    #[test]
    fn aligned_handle_mirrors_collinearly_and_upsert_snaps() {
        let mut curve = FCurve::new(vec![
            CurveKey::new(0.0, 0.0),
            CurveKey::new(2.0, 1.0),
            CurveKey::new(4.0, 0.0),
        ]);
        curve.set_handle(1, true, 0.6, 0.3);
        let k = &curve.keys[1];
        assert_eq!(k.handle_mode, HandleMode::Aligned);
        assert!((k.in_handle[0] / k.in_handle[1] - 2.0).abs() < 1e-4);

        let idx = curve.upsert_key(2.004, 1.5, 1.0 / 120.0);
        assert_eq!(idx, 1);
        assert_eq!(curve.keys.len(), 3);
        assert!((curve.keys[1].value - 1.5).abs() < 1e-6);
    }

    #[test]
    fn sampled_track_interpolates_cleanly() {
        let s = SampledTrack {
            start: 1.0,
            fps: 2.0,
            values: vec![0.0, 2.0, 6.0],
        };
        assert_eq!(s.eval(0.0), 0.0);
        assert!((s.eval(1.25) - 1.0).abs() < 1e-5);
        assert!((s.eval(1.75) - 4.0).abs() < 1e-5);
        assert_eq!(s.eval(5.0), 6.0);
    }
}
