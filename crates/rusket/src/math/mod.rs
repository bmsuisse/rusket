//! Shared numerical primitives: safe SIMD kernels, deterministic PRNG,
//! activation functions, and memory-bounded top-k scoring.

pub mod activations;
pub mod rng;
pub mod scoring;
pub mod simd;
