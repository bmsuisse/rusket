//! Deterministic XorShift64 PRNG and factor initialization helpers.

/// Fast deterministic XorShift64 PRNG with zero-seed protection.
#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    /// Create a new PRNG seeded with `seed` (mapping `0` to `0xbad5eed`).
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xbad5eed } else { seed },
        }
    }

    /// Generate the next raw `u64` value.
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Generate a uniform `f32` in `[0.0, 1.0)`.
    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        let v = self.next_u64() & 0x00FF_FFFF;
        (v as f32) / (0x0100_0000 as f32)
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)`.
    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        let v = self.next_u64() >> 11;
        (v as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Return a random index in `[0, max)`.
    ///
    /// # Panics
    ///
    /// Panics if `max == 0`.
    #[inline(always)]
    pub fn next_usize(&mut self, max: usize) -> usize {
        debug_assert!(max > 0);
        (self.next_u64() % max as u64) as usize
    }

    /// Perform an in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Generate random latent factors of shape `(n, k)` in `[-scale, scale]`
/// where `scale = 1 / sqrt(k)`.
pub fn random_factors(n: usize, k: usize, seed: u64) -> Vec<f32> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut rng = XorShift64::new(seed);
    let scale = 1.0 / (k as f32).sqrt();
    let mut out = vec![0.0f32; n * k];
    for v in &mut out {
        *v = (rng.next_f32() * 2.0 - 1.0) * scale;
    }
    out
}

/// Generate random flat factors of length `size` in `[-0.01, 0.01]`.
pub fn random_factors_flat(size: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let scale = 0.01f32;
    let mut out = vec![0.0f32; size];
    for v in &mut out {
        *v = (rng.next_f32() * 2.0 - 1.0) * scale;
    }
    out
}

/// Generate a normally-distributed vector via Box-Muller transform.
pub fn randn_vec(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (1e-7 + rng.next_f32() * (1.0 - 1e-7)).min(1.0);
        let v = rng.next_f32() * std::f32::consts::TAU;
        let z = (-2.0 * u.ln()).sqrt() * v.cos();
        out.push(z * scale);
    }
    out
}
