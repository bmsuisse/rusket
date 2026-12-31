//! Reusable serde adapters for `ahash` collections serialized as JSON-safe sequences.

use std::hash::Hash;

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Serialize/deserialize an `AHashMap<K, V>` as a sequence of `(K, V)` pairs.
pub mod serde_amap {
    use super::*;

    /// Serialize map entries as a vector of `(key, value)` pairs.
    pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize,
        V: Serialize,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    /// Deserialize a vector of `(key, value)` pairs into an `AHashMap`.
    pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let entries: Vec<(K, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Serialize/deserialize an `AHashMap<K, V>` as deterministically sorted `(K, V)` pairs.
pub mod serde_amap_sorted {
    use super::*;

    /// Serialize map entries sorted by key as a vector of `(key, value)` pairs.
    pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize + Ord,
        V: Serialize,
    {
        let mut entries: Vec<(&K, &V)> = map.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        entries.serialize(serializer)
    }

    /// Deserialize a vector of `(key, value)` pairs into an `AHashMap`.
    pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let entries: Vec<(K, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Serialize/deserialize an `Option<AHashSet<T>>` as an optional sequence of values.
pub mod serde_opt_aset {
    use super::*;

    /// Serialize an optional hash set as an optional vector.
    pub fn serialize<S, T>(opt: &Option<AHashSet<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        let vec_opt: Option<Vec<&T>> = opt.as_ref().map(|s| s.iter().collect());
        vec_opt.serialize(serializer)
    }

    /// Deserialize an optional vector into an optional `AHashSet`.
    pub fn deserialize<'de, D, T>(deserializer: D) -> Result<Option<AHashSet<T>>, D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de> + Eq + Hash,
    {
        let vec_opt: Option<Vec<T>> = Option::deserialize(deserializer)?;
        Ok(vec_opt.map(|v| v.into_iter().collect()))
    }
}

/// Serialize/deserialize nested `AHashMap<K, AHashMap<K2, V>>` as nested pair sequences.
pub mod serde_nested_amap {
    use super::*;

    /// Serialize nested maps as vectors of `(k, vec![(k2, v)])`.
    pub fn serialize<S, K, K2, V>(map: &AHashMap<K, AHashMap<K2, V>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize,
        K2: Serialize,
        V: Serialize,
    {
        let entries: Vec<(&K, Vec<(&K2, &V)>)> = map.iter().map(|(k, inner)| (k, inner.iter().collect())).collect();
        entries.serialize(serializer)
    }

    /// Deserialize nested vectors of pairs into nested `AHashMap`s.
    pub fn deserialize<'de, D, K, K2, V>(deserializer: D) -> Result<AHashMap<K, AHashMap<K2, V>>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        K2: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let entries: Vec<(K, Vec<(K2, V)>)> = Vec::deserialize(deserializer)?;
        Ok(entries
            .into_iter()
            .map(|(k, inner)| (k, inner.into_iter().collect()))
            .collect())
    }
}
