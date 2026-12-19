//! Scalar instruction stream. Operands always refer to earlier instructions.
//! Offline baking and live input run exactly the same fixed-step kernel.
use crate::{Graph, SampledTrack, Track, TrackId, TrackKind};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Time,
    Const(f64),
    Track(TrackId),
    Input(TrackId, Vec<f32>),
    Noise(u64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Pow(usize, usize),
    Mod(usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    Sin(usize),
    Cos(usize),
    Abs(usize),
    Exp(usize),
    Floor(usize),
    Smooth(usize, f64),
    Integrate(usize),
    Derivative(usize),
    Delay(usize, usize),
    Threshold(usize, f64),
    Trigger(usize, f64),
    Decay(usize, f64),
    Spring(usize, f64, f64),
    Hold(usize, usize),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Signals {
    pub hz: u32,
    pub ops: Vec<Op>,
    /// Optional one-based source lines in the loaded Python scene, aligned with ops.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_lines: Vec<Option<u32>>,
    pub outputs: BTreeMap<TrackId, usize>,
}

pub struct Runtime {
    hz: u32,
    ops: Vec<Op>,
    tick: u64,
    values: Vec<f64>,
    memory: Vec<f64>,
    delays: HashMap<usize, Vec<f64>>,
}

impl Signals {
    pub fn source_line(&self, index: usize) -> Option<u32> {
        self.ops.get(index)?;
        self.source_lines
            .get(index)
            .copied()
            .flatten()
            .filter(|&line| line > 0)
    }

    /// A single Python expression can emit several instructions. Prefer the last
    /// published result on that line, then the last intermediate instruction.
    pub fn instruction_at_line(&self, line: u32) -> Option<usize> {
        self.outputs
            .values()
            .copied()
            .filter(|&i| self.source_line(i) == Some(line))
            .max()
            .or_else(|| {
                (0..self.ops.len())
                    .rev()
                    .find(|&i| self.source_line(i) == Some(line))
            })
    }

    pub fn runtime(&self, tracks: &BTreeMap<TrackId, Track>) -> Result<Runtime, String> {
        use Op::*;
        if !(1..=4096).contains(&self.hz) || self.ops.len() > 65536 {
            return Err("invalid signal rate or program size".into());
        }
        let mut delays = HashMap::new();
        let mut budget = 1_000_000usize;
        for (i, op) in self.ops.iter().enumerate() {
            let valid = match *op {
                Time | Noise(_) => true,
                Const(c) => c.is_finite(),
                Input(ref id, ref samples) => {
                    self.outputs.get(id) == Some(&i)
                        && !samples.is_empty()
                        && samples.iter().all(|v| v.is_finite())
                }
                Track(ref id) => tracks.contains_key(id) && !self.outputs.contains_key(id),
                Add(a, b)
                | Sub(a, b)
                | Mul(a, b)
                | Div(a, b)
                | Mod(a, b)
                | Pow(a, b)
                | Min(a, b)
                | Max(a, b)
                | Hold(a, b) => a < i && b < i,
                Sin(a) | Cos(a) | Abs(a) | Exp(a) | Floor(a) | Integrate(a) | Derivative(a) => {
                    a < i
                }
                Smooth(a, t) | Decay(a, t) => a < i && t > 0.0 && t.is_finite(),
                Threshold(a, t) | Trigger(a, t) => a < i && t.is_finite(),
                Spring(a, k, d) => a < i && k > 0.0 && d >= 0.0 && k.is_finite() && d.is_finite(),
                Delay(a, n) => {
                    if n == 0 || n > budget {
                        return Err("invalid signal delay".into());
                    }
                    budget -= n;
                    delays.insert(i, vec![0.0; n]);
                    a < i
                }
            };
            if !valid {
                return Err(format!("invalid signal instruction {i}: {op:?}"));
            }
        }
        if self.outputs.values().any(|&i| i >= self.ops.len()) {
            return Err("unknown signal output".into());
        }
        Ok(Runtime {
            hz: self.hz,
            ops: self.ops.clone(),
            tick: 0,
            values: vec![0.0; self.ops.len()],
            memory: vec![0.0; self.ops.len()],
            delays,
        })
    }
}

impl Runtime {
    pub fn step(
        &mut self,
        tracks: &BTreeMap<TrackId, Track>,
        live: &HashMap<TrackId, f32>,
    ) -> Result<&[f64], String> {
        use Op::*;
        let dt = 1.0 / self.hz as f64;
        let time = self.tick as f64 / self.hz as f64;
        let v = &mut self.values;
        for (i, op) in self.ops.iter().enumerate() {
            let m = &mut self.memory[i];
            let old = v[i];
            let x = match *op {
                Time => time,
                Const(c) => c,
                Input(ref id, ref samples) => live
                    .get(id)
                    .copied()
                    .unwrap_or_else(|| samples[(self.tick as usize).min(samples.len() - 1)])
                    as f64,
                Track(ref id) => tracks
                    .get(id)
                    .ok_or_else(|| format!("missing source {id}"))?
                    .eval(time) as f64,
                Noise(seed) => {
                    // SplitMix64 indexed by tick, independent of traversal order.
                    let mut z = seed.wrapping_add((self.tick + 1).wrapping_mul(0x9e3779b97f4a7c15));
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
                }
                Add(a, b) => v[a] + v[b],
                Sub(a, b) => v[a] - v[b],
                Mul(a, b) => v[a] * v[b],
                Div(a, b) => v[a] / v[b],
                Mod(a, b) => v[a].rem_euclid(v[b]),
                Pow(a, b) => v[a].powf(v[b]),
                Min(a, b) => v[a].min(v[b]),
                Max(a, b) => v[a].max(v[b]),
                Sin(a) => v[a].sin(),
                Cos(a) => v[a].cos(),
                Abs(a) => v[a].abs(),
                Exp(a) => v[a].exp(),
                Floor(a) => v[a].floor(),
                Smooth(a, t) => {
                    if self.tick == 0 {
                        v[a]
                    } else {
                        old + (v[a] - old) * (-(-dt / t).exp_m1())
                    }
                }
                Integrate(a) => {
                    let y = if self.tick == 0 {
                        0.0
                    } else {
                        old + dt * (*m + v[a]) * 0.5
                    };
                    *m = v[a];
                    y
                }
                Derivative(a) => {
                    let y = if self.tick == 0 {
                        0.0
                    } else {
                        (v[a] - *m) / dt
                    };
                    *m = v[a];
                    y
                }
                Delay(a, n) => std::mem::replace(
                    &mut self.delays.get_mut(&i).unwrap()[self.tick as usize % n],
                    v[a],
                ),
                Threshold(a, t) => f64::from(v[a] >= t),
                Trigger(a, t) => {
                    let high = v[a] >= t;
                    let y = f64::from(high && *m == 0.0);
                    *m = f64::from(high);
                    y
                }
                Decay(a, t) => v[a].max(old * (-dt / t).exp()),
                Spring(a, k, d) => {
                    *m = (*m + dt * k * (v[a] - old)) / (1.0 + dt * d + dt * dt * k);
                    old + dt * *m
                }
                Hold(a, b) => {
                    let y = if v[b] > 0.0 && *m <= 0.0 { v[a] } else { old };
                    *m = v[b];
                    y
                }
            };
            if !x.is_finite() {
                return Err(format!(
                    "non-finite signal at tick {}, instruction {i}",
                    self.tick
                ));
            }
            v[i] = x;
        }
        self.tick += 1;
        Ok(v)
    }
}

impl Graph {
    pub fn bake_signals(&mut self) -> Result<(), String> {
        let Some(p) = &self.signals else {
            return Ok(());
        };
        let mut rt = p.runtime(&self.tracks)?;
        let count = (self.scene.duration * p.hz as f64).ceil();
        if !(0.0..=10_000_000.0).contains(&count)
            || (count + 1.0) * p.outputs.len() as f64 > 16_000_000.0
            || (count + 1.0) * p.ops.len() as f64 > 200_000_000.0
        {
            return Err("signal bake exceeds sample or operation budget".into());
        }
        let mut buffers = vec![Vec::new(); p.outputs.len()];
        let empty = HashMap::new();
        for _ in 0..=count as usize {
            let values = rt.step(&self.tracks, &empty)?;
            for (buf, &idx) in buffers.iter_mut().zip(p.outputs.values()) {
                let value = values[idx] as f32;
                if !value.is_finite() {
                    return Err("signal output exceeds f32 range".into());
                }
                buf.push(value);
            }
        }
        for (id, values) in p.outputs.keys().zip(buffers) {
            self.tracks.insert(
                id.clone(),
                Track {
                    id: id.clone(),
                    kind: TrackKind::Sampled(SampledTrack {
                        start: 0.0,
                        fps: p.hz as f64,
                        values,
                    }),
                },
            );
        }
        Ok(())
    }
}
