//! Exact rational frame rates and drift-free integer sample timestamps.

use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};
use thiserror::Error;

/// Errors raised when constructing or parsing rational frame rates or durations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TimeError {
    #[error("frame rate numerator and denominator must both be positive")]
    NonPositiveFrameRate,
    #[error("invalid frame rate `{0}`: expected `<int>` or `<num>/<den>`")]
    InvalidFrameRateFormat(String),
    #[error("timeline duration must be finite and positive")]
    InvalidDuration,
    #[error("timeline duration and frame rate exceed supported u64 frame range")]
    FrameRangeOverflow,
}

/// Frames per second stored as a reduced positive rational (`numerator / denominator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawRate", into = "RawRate")]
pub struct FrameRate {
    numerator: u32,
    denominator: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRate {
    numerator: u32,
    denominator: u32,
}

impl FrameRate {
    /// Constructs a reduced rational frame rate, rejecting zero numerator or denominator.
    pub fn new(numerator: u32, denominator: u32) -> Result<Self, TimeError> {
        if numerator == 0 || denominator == 0 {
            return Err(TimeError::NonPositiveFrameRate);
        }
        let gcd = gcd_u32(numerator, denominator);
        Ok(Self {
            numerator: numerator / gcd,
            denominator: denominator / gcd,
        })
    }

    pub fn numerator(self) -> u32 {
        self.numerator
    }

    pub fn denominator(self) -> u32 {
        self.denominator
    }

    pub fn as_f64(self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator)
    }

    /// Creates an exact sample timestamp for integer `frame`.
    pub fn sample(self, frame: u64) -> Sample {
        Sample { frame, fps: self }
    }

    /// Number of integer frames strictly before `duration` seconds (`[0, count)`).
    pub fn frame_count(self, duration: f64) -> Result<u64, TimeError> {
        if !duration.is_finite() || duration <= 0.0 {
            return Err(TimeError::InvalidDuration);
        }
        if duration > self.sample(u64::MAX).seconds() {
            return Err(TimeError::FrameRangeOverflow);
        }
        let (mut lo, mut hi) = (0u64, u64::MAX);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.sample(mid).seconds() < duration {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }
}

impl Default for FrameRate {
    fn default() -> Self {
        Self {
            numerator: 60,
            denominator: 1,
        }
    }
}

impl TryFrom<RawRate> for FrameRate {
    type Error = TimeError;
    fn try_from(rate: RawRate) -> Result<Self, Self::Error> {
        Self::new(rate.numerator, rate.denominator)
    }
}

impl From<FrameRate> for RawRate {
    fn from(rate: FrameRate) -> Self {
        Self {
            numerator: rate.numerator,
            denominator: rate.denominator,
        }
    }
}

impl fmt::Display for FrameRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator == 1 {
            write!(f, "{}", self.numerator)
        } else {
            write!(f, "{}/{}", self.numerator, self.denominator)
        }
    }
}

impl FromStr for FrameRate {
    type Err = TimeError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        let parts: Vec<_> = trimmed.split('/').collect();
        match parts.as_slice() {
            [n] => {
                let num = n
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| TimeError::InvalidFrameRateFormat(value.to_string()))?;
                Self::new(num, 1)
            }
            [n, d] => {
                let num = n
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| TimeError::InvalidFrameRateFormat(value.to_string()))?;
                let den = d
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| TimeError::InvalidFrameRateFormat(value.to_string()))?;
                Self::new(num, den)
            }
            _ => Err(TimeError::InvalidFrameRateFormat(value.to_string())),
        }
    }
}

/// An exact sample point on the timeline identified by integer frame index and rational rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Sample {
    pub frame: u64,
    pub fps: FrameRate,
}

impl Sample {
    /// Converts to seconds using `u128` multiplication to avoid cumulative float drift.
    pub fn seconds(self) -> f64 {
        let num = u128::from(self.frame) * u128::from(self.fps.denominator);
        num as f64 / f64::from(self.fps.numerator)
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_rate_reduces_and_avoids_drift() {
        let fps: FrameRate = "60000/2002".parse().unwrap();
        assert_eq!(fps.to_string(), "30000/1001");
        assert_eq!(fps.sample(30_000).seconds(), 1001.0);
        assert!("60/0".parse::<FrameRate>().is_err());
        assert!(serde_json::from_str::<FrameRate>(r#"{"numerator":0,"denominator":1}"#).is_err());
    }

    #[test]
    fn frame_count_matches_exact_sample_boundaries() {
        let fps = FrameRate::new(30_000, 1001).unwrap();
        assert_eq!(fps.frame_count(1001.0).unwrap(), 30_000);
        assert_eq!(FrameRate::default().frame_count(6.0).unwrap(), 360);
        assert_eq!(FrameRate::new(30, 1).unwrap().frame_count(0.1).unwrap(), 3);
        for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            assert!(fps.frame_count(bad).is_err());
        }
    }
}
