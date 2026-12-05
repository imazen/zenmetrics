//! Opt-in JXL-RDO fork of the frozen Margarine row-Malta candidate.
//! `jxl-rdo` enables native planar ingress and reusable reference preparation.
//! `zenpsy` adds the generic metric adapter. Neither changes the canonical CLI.
#![forbid(unsafe_code)]
#![allow(dead_code, deprecated)]
#![allow(clippy::manual_midpoint, clippy::chunks_exact_to_as_chunks)]
#[cfg(feature = "jxl-rdo")]
include!("rdo_kernel.rs");
