//! Safe SIMD-accelerated vector kernels with runtime AVX2+FMA dispatch on x86/x86_64.
//!
//! Every public function enforces equal slice lengths in release builds before
//! delegating to unchecked/vectorized inner kernels.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::sync::OnceLock;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// Compute the dot product `sum(a[i] * b[i])`.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            // SAFETY: CPU supports AVX2+FMA and `a.len() == b.len()` is asserted above.
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_portable(a, b)
}

#[inline]
fn dot_portable(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len();
    debug_assert_eq!(k, b.len());
    let chunks = k / 8;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut idx = 0;
    for _ in 0..chunks {
        // SAFETY: `idx + 8 <= k == a.len() == b.len()`.
        unsafe {
            s0 += *a.get_unchecked(idx) * *b.get_unchecked(idx);
            s1 += *a.get_unchecked(idx + 1) * *b.get_unchecked(idx + 1);
            s2 += *a.get_unchecked(idx + 2) * *b.get_unchecked(idx + 2);
            s3 += *a.get_unchecked(idx + 3) * *b.get_unchecked(idx + 3);
            s4 += *a.get_unchecked(idx + 4) * *b.get_unchecked(idx + 4);
            s5 += *a.get_unchecked(idx + 5) * *b.get_unchecked(idx + 5);
            s6 += *a.get_unchecked(idx + 6) * *b.get_unchecked(idx + 6);
            s7 += *a.get_unchecked(idx + 7) * *b.get_unchecked(idx + 7);
        }
        idx += 8;
    }
    while idx < k {
        // SAFETY: `idx < k == a.len() == b.len()`.
        unsafe {
            s0 += *a.get_unchecked(idx) * *b.get_unchecked(idx);
        }
        idx += 1;
    }
    (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let k = a.len();
    let chunks = k / 8;
    let mut idx = 0usize;
    let mut acc = _mm256_setzero_ps();
    for _ in 0..chunks {
        // SAFETY: caller guarantees `a.len() == b.len()` and `idx + 8 <= k`.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        idx += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` has exact length 8.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while idx < k {
        // SAFETY: `idx < k == a.len() == b.len()`.
        unsafe {
            sum += *a.get_unchecked(idx) * *b.get_unchecked(idx);
        }
        idx += 1;
    }
    sum
}

/// Compute `y[i] += alpha * x[i]` in place.
///
/// # Panics
///
/// Panics if `x.len() != y.len()`.
#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            // SAFETY: CPU supports AVX2+FMA and `x.len() == y.len()` is asserted above.
            unsafe { axpy_avx2(alpha, x, y) };
            return;
        }
    }
    axpy_portable(alpha, x, y);
}

#[inline]
fn axpy_portable(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    let chunks = n / 8;
    let mut idx = 0;
    for _ in 0..chunks {
        // SAFETY: `idx + 8 <= n == x.len() == y.len()`.
        unsafe {
            *y.get_unchecked_mut(idx) += alpha * *x.get_unchecked(idx);
            *y.get_unchecked_mut(idx + 1) += alpha * *x.get_unchecked(idx + 1);
            *y.get_unchecked_mut(idx + 2) += alpha * *x.get_unchecked(idx + 2);
            *y.get_unchecked_mut(idx + 3) += alpha * *x.get_unchecked(idx + 3);
            *y.get_unchecked_mut(idx + 4) += alpha * *x.get_unchecked(idx + 4);
            *y.get_unchecked_mut(idx + 5) += alpha * *x.get_unchecked(idx + 5);
            *y.get_unchecked_mut(idx + 6) += alpha * *x.get_unchecked(idx + 6);
            *y.get_unchecked_mut(idx + 7) += alpha * *x.get_unchecked(idx + 7);
        }
        idx += 8;
    }
    while idx < n {
        // SAFETY: `idx < n == x.len() == y.len()`.
        unsafe {
            *y.get_unchecked_mut(idx) += alpha * *x.get_unchecked(idx);
        }
        idx += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = x.len();
    let chunks = n / 8;
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0usize;
    for _ in 0..chunks {
        // SAFETY: caller guarantees `x.len() == y.len()` and `idx + 8 <= n`.
        unsafe {
            let vx = _mm256_loadu_ps(x.as_ptr().add(idx));
            let vy = _mm256_loadu_ps(y.as_ptr().add(idx));
            _mm256_storeu_ps(y.as_mut_ptr().add(idx), _mm256_fmadd_ps(va, vx, vy));
        }
        idx += 8;
    }
    while idx < n {
        // SAFETY: `idx < n == x.len() == y.len()`.
        unsafe {
            *y.get_unchecked_mut(idx) += alpha * *x.get_unchecked(idx);
        }
        idx += 1;
    }
}

/// Compute squared Euclidean distance `sum((a[i] - b[i])^2)`.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dist_sq(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dist_sq: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            // SAFETY: CPU supports AVX2+FMA and `a.len() == b.len()` is asserted above.
            return unsafe { dist_sq_avx2(a, b) };
        }
    }
    dist_sq_portable(a, b)
}

#[inline]
fn dist_sq_portable(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len();
    debug_assert_eq!(k, b.len());
    let chunks = k / 8;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut idx = 0;
    for _ in 0..chunks {
        // SAFETY: `idx + 8 <= k == a.len() == b.len()`.
        unsafe {
            let d0 = *a.get_unchecked(idx) - *b.get_unchecked(idx);
            let d1 = *a.get_unchecked(idx + 1) - *b.get_unchecked(idx + 1);
            let d2 = *a.get_unchecked(idx + 2) - *b.get_unchecked(idx + 2);
            let d3 = *a.get_unchecked(idx + 3) - *b.get_unchecked(idx + 3);
            let d4 = *a.get_unchecked(idx + 4) - *b.get_unchecked(idx + 4);
            let d5 = *a.get_unchecked(idx + 5) - *b.get_unchecked(idx + 5);
            let d6 = *a.get_unchecked(idx + 6) - *b.get_unchecked(idx + 6);
            let d7 = *a.get_unchecked(idx + 7) - *b.get_unchecked(idx + 7);
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
            s4 += d4 * d4;
            s5 += d5 * d5;
            s6 += d6 * d6;
            s7 += d7 * d7;
        }
        idx += 8;
    }
    while idx < k {
        // SAFETY: `idx < k == a.len() == b.len()`.
        unsafe {
            let d = *a.get_unchecked(idx) - *b.get_unchecked(idx);
            s0 += d * d;
        }
        idx += 1;
    }
    (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dist_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let k = a.len();
    let chunks = k / 8;
    let mut idx = 0usize;
    let mut acc = _mm256_setzero_ps();
    for _ in 0..chunks {
        // SAFETY: caller guarantees `a.len() == b.len()` and `idx + 8 <= k`.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            let diff = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(diff, diff, acc);
        }
        idx += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` has exact length 8.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while idx < k {
        // SAFETY: `idx < k == a.len() == b.len()`.
        unsafe {
            let d = *a.get_unchecked(idx) - *b.get_unchecked(idx);
            sum += d * d;
        }
        idx += 1;
    }
    sum
}

/// Compute cosine similarity between two equal-length vectors.
///
/// Returns `0.0` if either vector has zero norm.
#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let ab = dot(a, b);
    let aa = dot(a, a);
    let bb = dot(b, b);
    let denom = (aa * bb).sqrt();
    if denom == 0.0 { 0.0 } else { ab / denom }
}

/// Compute L2 norm of a vector.
#[inline]
pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

/// Compute the integer dot product `sum((a[i] as i32) * (b[i] as i32))` for `i8` slices.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8: slice lengths must match");
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (ca, cb) in ac.iter().zip(bc) {
        s0 += (ca[0] as i32) * (cb[0] as i32);
        s1 += (ca[1] as i32) * (cb[1] as i32);
        s2 += (ca[2] as i32) * (cb[2] as i32);
        s3 += (ca[3] as i32) * (cb[3] as i32);
        s4 += (ca[4] as i32) * (cb[4] as i32);
        s5 += (ca[5] as i32) * (cb[5] as i32);
        s6 += (ca[6] as i32) * (cb[6] as i32);
        s7 += (ca[7] as i32) * (cb[7] as i32);
    }
    for (&xa, &xb) in ar.iter().zip(br) {
        s0 += (xa as i32) * (xb as i32);
    }
    (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32) * 0.5 + seed - (i as f32 % 3.0) * 0.25)
            .collect()
    }

    const LENGTHS: [usize; 9] = [0, 1, 7, 8, 9, 31, 32, 33, 1000];

    #[test]
    fn dot_matches_reference() {
        for &len in &LENGTHS {
            let a = make(len, 1.0);
            let b = make(len, -2.0);
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = dot(&a, &b);
            assert!((got - expected).abs() <= 1e-3 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn axpy_matches_reference() {
        for &len in &LENGTHS {
            let x = make(len, 2.0);
            let mut y = make(len, -1.0);
            let mut expected = y.clone();
            for (yi, xi) in expected.iter_mut().zip(&x) {
                *yi += 0.37 * xi;
            }
            axpy(0.37, &x, &mut y);
            for (g, e) in y.iter().zip(&expected) {
                assert!((g - e).abs() <= 1e-4 * e.abs().max(1.0));
            }
        }
    }

    #[test]
    fn dist_sq_matches_reference() {
        for &len in &LENGTHS {
            let a = make(len, 1.25);
            let b = make(len, -3.5);
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            let got = dist_sq(&a, &b);
            assert!((got - expected).abs() <= 1e-3 * expected.abs().max(1.0));
        }
    }

    #[test]
    #[should_panic(expected = "slice lengths must match")]
    fn dot_panics_on_mismatched_lengths() {
        let _ = dot(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "slice lengths must match")]
    fn axpy_panics_on_mismatched_lengths() {
        let mut y = [1.0];
        axpy(1.0, &[1.0, 2.0], &mut y);
    }

    #[test]
    #[should_panic(expected = "slice lengths must match")]
    fn dist_sq_panics_on_mismatched_lengths() {
        let _ = dist_sq(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    fn dot_i8_matches_reference() {
        for &len in &LENGTHS {
            let a: Vec<i8> = (0..len).map(|i| ((i as i32 * 37) % 255 - 127) as i8).collect();
            let b: Vec<i8> = (0..len).map(|i| ((i as i32 * 53 + 11) % 255 - 127) as i8).collect();
            let expected: i32 = a.iter().zip(&b).map(|(&x, &y)| (x as i32) * (y as i32)).sum();
            assert_eq!(dot_i8(&a, &b), expected);
        }
    }

    #[test]
    #[should_panic(expected = "slice lengths must match")]
    fn dot_i8_panics_on_mismatched_lengths() {
        let _ = dot_i8(&[1, 2], &[1]);
    }
}
