//! Shared numerical primitives: safe SIMD kernels, deterministic PRNG,
//! activation functions, and memory-bounded top-k scoring.

pub mod activations;
pub mod fusion;
pub mod mips;
pub mod rng;
pub mod scoring;
#[cfg(all(
    feature = "serde",
    any(
        feature = "mining",
        feature = "recommend",
        feature = "sequential",
        feature = "evaluation",
        feature = "embed"
    )
))]
pub mod serde_helpers;
pub mod simd;
