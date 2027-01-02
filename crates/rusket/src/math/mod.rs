pub mod mips;
pub mod scoring;
pub mod simd;

pub mod activations {
    #[inline(always)]
    pub fn sigmoid(x: f32) -> f32 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        }
    }

    #[inline(always)]
    pub fn log_sigmoid(x: f32) -> f32 {
        if x >= 0.0 {
            -((-x).exp().ln_1p())
        } else {
            x - x.exp().ln_1p()
        }
    }

    #[inline(always)]
    pub fn bce_with_logits(x: f32, y: f32) -> f32 {
        x.max(0.0) - x * y + (-x.abs()).exp().ln_1p()
    }

    pub fn softmax_in_place(x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for slot in x.iter_mut() {
            let e = (*slot - peak).exp();
            *slot = e;
            total += e;
        }
        if total > 0.0 && total.is_finite() {
            let scale = 1.0 / total;
            for slot in x.iter_mut() {
                *slot *= scale;
            }
        }
    }
}

pub mod rng {
    // Deterministic XorShift64; seed 0 is remapped so state is never stuck at 0.
    #[derive(Debug, Clone)]
    pub struct XorShift64 {
        state: u64,
    }

    impl XorShift64 {
        #[inline]
        pub fn new(seed: u64) -> Self {
            Self {
                state: if seed == 0 { 0xbad5eed } else { seed },
            }
        }

        #[inline(always)]
        pub fn next_u64(&mut self) -> u64 {
            let mut s = self.state;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.state = s;
            s
        }

        #[inline(always)]
        pub fn next_f32(&mut self) -> f32 {
            (self.next_u64() & 0x00FF_FFFF) as f32 / (1u32 << 24) as f32
        }

        #[inline(always)]
        pub fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        }

        #[inline(always)]
        pub fn next_usize(&mut self, max: usize) -> usize {
            debug_assert!(max > 0);
            (self.next_u64() % max as u64) as usize
        }

        pub fn shuffle<T>(&mut self, slice: &mut [T]) {
            for i in (1..slice.len()).rev() {
                let j = self.next_usize(i + 1);
                slice.swap(i, j);
            }
        }
    }

    pub fn random_factors(n: usize, k: usize, seed: u64) -> Vec<f32> {
        if n == 0 || k == 0 {
            return Vec::new();
        }
        let mut rng = XorShift64::new(seed);
        let scale = 1.0 / (k as f32).sqrt();
        (0..n * k).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    }

    pub fn random_factors_flat(size: usize, seed: u64) -> Vec<f32> {
        let mut rng = XorShift64::new(seed);
        (0..size).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.01f32).collect()
    }

    pub fn randn_vec(n: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut rng = XorShift64::new(seed);
        (0..n)
            .map(|_| {
                let u = (1e-7 + rng.next_f32() * (1.0 - 1e-7)).min(1.0);
                let theta = rng.next_f32() * std::f32::consts::TAU;
                (-2.0 * u.ln()).sqrt() * theta.cos() * scale
            })
            .collect()
    }
}

pub mod fusion {
    use std::collections::{HashMap, HashSet};

    use crate::error::{Error, Result};
    use crate::math::scoring::cmp_score_desc;

    pub fn rrf_fuse(
        rankings: &[&[i32]],
        weights: Option<&[f32]>,
        rrf_k: f32,
        top_n: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if !rrf_k.is_finite() || rrf_k <= 0.0 {
            return Err(Error::InvalidParameter("rrf_k must be finite and > 0".into()));
        }
        if let Some(ws) = weights {
            if ws.len() != rankings.len() {
                return Err(Error::InvalidShape(format!(
                    "weights len {} != rankings len {}",
                    ws.len(),
                    rankings.len()
                )));
            }
            if ws.iter().any(|&w| !w.is_finite() || w < 0.0) {
                return Err(Error::InvalidParameter("weights must be finite and >= 0".into()));
            }
        }
        if top_n == 0 || rankings.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let k_f64 = rrf_k as f64;
        let mut acc: HashMap<i32, f64> = HashMap::new();
        let mut seen: HashSet<i32> = HashSet::new();

        for (idx, list) in rankings.iter().enumerate() {
            let weight = weights.map_or(1.0f64, |ws| ws[idx] as f64);
            if weight == 0.0 {
                continue;
            }
            seen.clear();
            let mut rank = 0usize;
            for &item in *list {
                if item < 0 || !seen.insert(item) {
                    continue;
                }
                rank += 1;
                *acc.entry(item).or_insert(0.0) += weight / (k_f64 + rank as f64);
            }
        }

        let mut pairs: Vec<(i32, f32)> = acc
            .into_iter()
            .filter_map(|(id, val)| {
                let s = val as f32;
                s.is_finite().then_some((id, s))
            })
            .collect();
        if pairs.len() > top_n {
            pairs.select_nth_unstable_by(top_n - 1, cmp_score_desc);
            pairs.truncate(top_n);
        }
        pairs.sort_unstable_by(cmp_score_desc);
        Ok(pairs.into_iter().unzip())
    }
}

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
pub mod serde_helpers {
    use std::hash::Hash;

    use ahash::{AHashMap, AHashSet};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub mod serde_amap {
        use super::*;

        pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
            K: Serialize,
            V: Serialize,
        {
            map.iter().collect::<Vec<(&K, &V)>>().serialize(serializer)
        }

        pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
        where
            D: Deserializer<'de>,
            K: Deserialize<'de> + Eq + Hash,
            V: Deserialize<'de>,
        {
            Ok(Vec::<(K, V)>::deserialize(deserializer)?.into_iter().collect())
        }
    }

    pub mod serde_amap_sorted {
        use super::*;

        pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
            K: Serialize + Ord,
            V: Serialize,
        {
            let mut items: Vec<(&K, &V)> = map.iter().collect();
            items.sort_unstable_by(|a, b| a.0.cmp(b.0));
            items.serialize(serializer)
        }

        pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
        where
            D: Deserializer<'de>,
            K: Deserialize<'de> + Eq + Hash,
            V: Deserialize<'de>,
        {
            Ok(Vec::<(K, V)>::deserialize(deserializer)?.into_iter().collect())
        }
    }

    pub mod serde_opt_aset {
        use super::*;

        pub fn serialize<S, T>(opt: &Option<AHashSet<T>>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
            T: Serialize,
        {
            opt.as_ref()
                .map(|s| s.iter().collect::<Vec<&T>>())
                .serialize(serializer)
        }

        pub fn deserialize<'de, D, T>(deserializer: D) -> Result<Option<AHashSet<T>>, D::Error>
        where
            D: Deserializer<'de>,
            T: Deserialize<'de> + Eq + Hash,
        {
            Ok(Option::<Vec<T>>::deserialize(deserializer)?.map(|v| v.into_iter().collect()))
        }
    }

    pub mod serde_nested_amap {
        use super::*;

        pub fn serialize<S, K, K2, V>(map: &AHashMap<K, AHashMap<K2, V>>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
            K: Serialize,
            K2: Serialize,
            V: Serialize,
        {
            let entries: Vec<(&K, Vec<(&K2, &V)>)> = map.iter().map(|(k, v)| (k, v.iter().collect())).collect();
            entries.serialize(serializer)
        }

        pub fn deserialize<'de, D, K, K2, V>(deserializer: D) -> Result<AHashMap<K, AHashMap<K2, V>>, D::Error>
        where
            D: Deserializer<'de>,
            K: Deserialize<'de> + Eq + Hash,
            K2: Deserialize<'de> + Eq + Hash,
            V: Deserialize<'de>,
        {
            let entries = Vec::<(K, Vec<(K2, V)>)>::deserialize(deserializer)?;
            Ok(entries
                .into_iter()
                .map(|(k, inner)| (k, inner.into_iter().collect()))
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fusion::rrf_fuse;

    #[test]
    fn rrf_fuse_exact_and_deduplicates_within_list() {
        let r1 = [10, 20, 10, 30];
        let r2 = [20, 10, 40];
        let (ids, scores) = rrf_fuse(&[&r1[..], &r2[..]], Some(&[1.0, 2.0]), 60.0, 4).unwrap();
        // item 20: 1/62 + 2/61; item 10: 1/61 + 2/62; item 30: 1/63; item 40: 2/63
        assert_eq!(ids[0], 20);
        assert_eq!(ids[1], 10);
        assert_eq!(ids[2], 40);
        assert_eq!(ids[3], 30);
        assert!((scores[0] - (1.0 / 62.0 + 2.0 / 61.0)).abs() < 1e-6);
        assert!((scores[1] - (1.0 / 61.0 + 2.0 / 62.0)).abs() < 1e-6);
    }

    #[test]
    fn rrf_fuse_tie_breaks_ascending_and_validates() {
        let r1 = [5, 2];
        let r2 = [2, 5];
        let (ids, _) = rrf_fuse(&[&r1, &r2], None, 60.0, 2).unwrap();
        assert_eq!(ids, vec![2, 5]);
        assert!(rrf_fuse(&[&r1], None, 0.0, 2).is_err());
        assert!(rrf_fuse(&[&r1], Some(&[-1.0]), 60.0, 2).is_err());
        assert!(rrf_fuse(&[&r1], Some(&[1.0, 1.0]), 60.0, 2).is_err());
    }
}
