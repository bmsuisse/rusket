#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::sync::OnceLock;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn avx2_fma_supported() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_fma_supported() {
        // SAFETY: CPU feature check succeeded and equal lengths are asserted above.
        return unsafe { dot_avx2(a, b) };
    }
    dot_unrolled(a, b)
}

#[inline]
fn dot_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (ca, cb) in ac.iter().zip(bc) {
        for j in 0..8 {
            acc[j] += ca[j] * cb[j];
        }
    }
    for (&x, &y) in ar.iter().zip(br) {
        acc[0] += x * y;
    }
    (acc[0] + acc[1] + acc[2] + acc[3]) + (acc[4] + acc[5] + acc[6] + acc[7])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let mut vec_acc = _mm256_setzero_ps();
    for (ca, cb) in ac.iter().zip(bc) {
        unsafe {
            let va = _mm256_loadu_ps(ca.as_ptr());
            let vb = _mm256_loadu_ps(cb.as_ptr());
            vec_acc = _mm256_fmadd_ps(va, vb, vec_acc);
        }
    }
    let mut lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vec_acc) };
    let mut total: f32 = lanes.iter().sum();
    for (&x, &y) in ar.iter().zip(br) {
        total += x * y;
    }
    total
}

#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_fma_supported() {
        // SAFETY: CPU feature check succeeded and equal lengths are asserted above.
        unsafe { axpy_avx2(alpha, x, y) };
        return;
    }
    axpy_unrolled(alpha, x, y);
}

#[inline]
fn axpy_unrolled(alpha: f32, x: &[f32], y: &mut [f32]) {
    let (xc, xr) = x.as_chunks::<8>();
    let (yc, yr) = y.as_chunks_mut::<8>();
    for (cx, cy) in xc.iter().zip(yc.iter_mut()) {
        for j in 0..8 {
            cy[j] += alpha * cx[j];
        }
    }
    for (&xv, yv) in xr.iter().zip(yr.iter_mut()) {
        *yv += alpha * xv;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let (xc, xr) = x.as_chunks::<8>();
    let (yc, yr) = y.as_chunks_mut::<8>();
    let va = _mm256_set1_ps(alpha);
    for (cx, cy) in xc.iter().zip(yc.iter_mut()) {
        unsafe {
            let vx = _mm256_loadu_ps(cx.as_ptr());
            let vy = _mm256_loadu_ps(cy.as_ptr());
            _mm256_storeu_ps(cy.as_mut_ptr(), _mm256_fmadd_ps(va, vx, vy));
        }
    }
    for (&xv, yv) in xr.iter().zip(yr.iter_mut()) {
        *yv += alpha * xv;
    }
}

#[inline]
pub fn dist_sq(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dist_sq: slice lengths must match");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_fma_supported() {
        // SAFETY: CPU feature check succeeded and equal lengths are asserted above.
        return unsafe { dist_sq_avx2(a, b) };
    }
    dist_sq_unrolled(a, b)
}

#[inline]
fn dist_sq_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (ca, cb) in ac.iter().zip(bc) {
        for j in 0..8 {
            let d = ca[j] - cb[j];
            acc[j] += d * d;
        }
    }
    for (&x, &y) in ar.iter().zip(br) {
        let d = x - y;
        acc[0] += d * d;
    }
    (acc[0] + acc[1] + acc[2] + acc[3]) + (acc[4] + acc[5] + acc[6] + acc[7])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dist_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let mut vec_acc = _mm256_setzero_ps();
    for (ca, cb) in ac.iter().zip(bc) {
        unsafe {
            let diff = _mm256_sub_ps(_mm256_loadu_ps(ca.as_ptr()), _mm256_loadu_ps(cb.as_ptr()));
            vec_acc = _mm256_fmadd_ps(diff, diff, vec_acc);
        }
    }
    let mut lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vec_acc) };
    let mut total: f32 = lanes.iter().sum();
    for (&x, &y) in ar.iter().zip(br) {
        let d = x - y;
        total += d * d;
    }
    total
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let num = dot(a, b);
    let denom = (dot(a, a) * dot(b, b)).sqrt();
    if denom == 0.0 { 0.0 } else { num / denom }
}

#[inline]
pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8: slice lengths must match");
    let mut acc = [0i32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (ca, cb) in ac.iter().zip(bc) {
        for j in 0..8 {
            acc[j] += (ca[j] as i32) * (cb[j] as i32);
        }
    }
    for (&x, &y) in ar.iter().zip(br) {
        acc[0] += (x as i32) * (y as i32);
    }
    (acc[0] + acc[1] + acc[2] + acc[3]) + (acc[4] + acc[5] + acc[6] + acc[7])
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
