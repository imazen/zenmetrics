#![allow(dead_code)]

use core::fmt;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ButteraugliParams {
    hf_asymmetry: f32,
    xmul: f32,
    intensity_target: f32,
    single_resolution: bool,
}

impl Default for ButteraugliParams {
    fn default() -> Self {
        Self {
            hf_asymmetry: 1.0,
            xmul: 1.0,
            intensity_target: 80.0,
            single_resolution: false,
        }
    }
}

impl ButteraugliParams {
    pub(crate) fn with_intensity_target(mut self, v: f32) -> Self {
        self.intensity_target = v;
        self
    }

    pub(crate) fn with_single_resolution(mut self, v: bool) -> Self {
        self.single_resolution = v;
        self
    }

    pub(crate) fn hf_asymmetry(&self) -> f32 {
        self.hf_asymmetry
    }

    pub(crate) fn xmul(&self) -> f32 {
        self.xmul
    }

    pub(crate) fn intensity_target(&self) -> f32 {
        self.intensity_target
    }

    pub(crate) fn single_resolution(&self) -> bool {
        self.single_resolution
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ButteraugliError {
    Cancelled(enough::StopReason),
}

impl fmt::Display for ButteraugliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(reason) => write!(f, "cancelled: {reason:?}"),
        }
    }
}

impl std::error::Error for ButteraugliError {}
