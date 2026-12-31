use super::*;
use std::collections::HashSet;

fn make_clusters(n_clusters: usize, per_cluster: usize, dim: usize, spread: f32, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(n_clusters * per_cluster * dim);
    for c in 0..n_clusters {
        for _ in 0..per_cluster {
            for j in 0..dim {
                let base = if j == c % dim { 1.0 } else { 0.0 };
                out.push(base + (rng.next_f32() * 2.0 - 1.0) * spread);
            }
        }
    }
    out
}

#[test]
fn well_separated_clusters_share_prefix_and_reconstruct() {
    let (n_clusters, per_cluster, dim) = (4, 12, 8);
    let n_samples = n_clusters * per_cluster;
    let data = make_clusters(n_clusters, per_cluster, dim, 0.03, 7);

    for projected in [false, true] {
        let model = RqKMeans::new()
            .n_levels(2)
            .codebook_size(n_clusters)
            .max_iter(30)
            .projected(projected)
            .seed(42)
            .fit(&data, n_samples, dim)
            .unwrap();
        let codes = model.encode(&data, n_samples).unwrap();
        assert_eq!(codes.len(), n_samples * 2);
        for c in 0..n_clusters {
            let prefix = codes[c * per_cluster * 2];
            for j in 1..per_cluster {
                assert_eq!(codes[(c * per_cluster + j) * 2], prefix);
            }
        }
        assert!(model.reconstruction_error(&data, n_samples).unwrap() < 0.05);
    }
}

#[test]
fn reconstruction_error_decreases_with_levels() {
    let (dim, n_samples) = (12, 64);
    let mut rng = XorShift64::new(123);
    let data: Vec<f32> = (0..n_samples * dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

    for projected in [false, true] {
        let mut prev = f32::INFINITY;
        for levels in [1, 2, 3, 4] {
            let model = RqKMeans::new()
                .n_levels(levels)
                .codebook_size(8)
                .max_iter(25)
                .projected(projected)
                .seed(42)
                .fit(&data, n_samples, dim)
                .unwrap();
            let err = model.reconstruction_error(&data, n_samples).unwrap();
            assert!(
                err <= prev + 1e-5,
                "projected={projected} level {levels}: {err} > {prev}"
            );
            prev = err;
        }
    }
}

#[test]
fn encode_unique_eliminates_duplicate_collisions() {
    let dim = 4;
    let mut data = Vec::new();
    for _ in 0..5 {
        data.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
    }
    for _ in 0..3 {
        data.extend_from_slice(&[0.0f32, 1.0, 0.0, 0.0]);
    }
    let model = RqKMeans::new()
        .n_levels(2)
        .codebook_size(4)
        .deduplicate(true)
        .seed(9)
        .fit(&data, 8, dim)
        .unwrap();
    let unique = model.encode_unique(&data, 8).unwrap();
    assert_eq!(unique.len(), 8 * 3);
    let seen: HashSet<&[i32; 3]> = unique.as_chunks::<3>().0.iter().collect();
    assert_eq!(seen.len(), 8);
}

#[cfg(all(feature = "serde", feature = "safetensors"))]
#[test]
fn serde_json_round_trip_preserves_codes_and_error() {
    let data = make_clusters(3, 8, 6, 0.1, 99);
    let model = RqKMeans::new()
        .n_levels(3)
        .codebook_size(6)
        .projected(true)
        .seed(11)
        .fit(&data, 24, 6)
        .unwrap();
    let json = serde_json::to_string(&model).unwrap();
    let restored: RqKMeansModel = serde_json::from_str(&json).unwrap();
    assert_eq!(model.encode(&data, 24).unwrap(), restored.encode(&data, 24).unwrap());
    let (e1, e2) = (
        model.reconstruction_error(&data, 24).unwrap(),
        restored.reconstruction_error(&data, 24).unwrap(),
    );
    assert!((e1 - e2).abs() < 1e-6);
}

#[test]
fn assign_unique_codes_stability_dedup_and_rollback() {
    let (v1, v2) = ([1.0f32, 0.0, 0.0, 0.0], [0.0f32, 1.0, 0.0, 0.0]);
    let flat = |vs: &[[f32; 4]]| vs.iter().flat_map(|v| *v).collect::<Vec<_>>();
    let keys = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    let data = flat(&[v1, v1, v1, v2]);
    let mut model = RqKMeans::new()
        .n_levels(2)
        .codebook_size(4)
        .seed(5)
        .fit(&data, 4, 4)
        .unwrap();
    assert!(model.assign_unique_codes(&[], &[]).unwrap().is_empty() && model.assign_unique_codes(&[], &[1.0]).is_err());

    let c1 = model
        .assign_unique_codes(&keys(&["a", "b", "b"]), &flat(&[v1, v1, v2]))
        .unwrap();
    assert_eq!(
        (model.assigned_count(), &c1[3..6], &c1[..2], c1[2], c1[5]),
        (2, &c1[6..9], &c1[3..5], 0, 1)
    );
    assert_eq!(
        (model.get_assigned_code("a"), model.get_assigned_code("missing")),
        (Some(&c1[..3]), None)
    );

    // Changed embedding for "a" and reordered batch preserve existing IDs and consume suffix 2 for "c".
    let c2 = model.assign_unique_codes(&keys(&["c", "a"]), &flat(&[v1, v2])).unwrap();
    assert_eq!((&c2[3..6], &c2[..2], c2[2]), (&c1[..3], &c1[..2], 2));

    // Atomic rollback on NaN, empty key, or i32::MAX suffix overflow after valid entries.
    let (snap_next, snap_codes) = (model.next_suffix_by_prefix.clone(), model.assigned_codes.clone());
    assert!(matches!(
        model.assign_unique_codes(&keys(&["d", "e"]), &flat(&[v1, [f32::NAN, 0.0, 0.0, 0.0]])),
        Err(Error::NumericalFailure(_))
    ));
    assert!(matches!(
        model.assign_unique_codes(&keys(&["d", ""]), &flat(&[v1, v2])),
        Err(Error::InvalidParameter(_))
    ));
    assert_eq!(
        (&model.next_suffix_by_prefix, &model.assigned_codes),
        (&snap_next, &snap_codes)
    );

    model.next_suffix_by_prefix.insert(c1[..2].to_vec(), i32::MAX - 1);
    let snap_next = model.next_suffix_by_prefix.clone();
    assert!(matches!(
        model.assign_unique_codes(&keys(&["f", "g"]), &flat(&[v1, v1])),
        Err(Error::CapacityExceeded(_))
    ));
    assert_eq!((&model.next_suffix_by_prefix, model.assigned_count()), (&snap_next, 3));
}

#[test]
fn decode_accepts_base_and_full_strides() {
    let data = make_clusters(3, 4, 4, 0.05, 17);
    let model = RqKMeans::new()
        .n_levels(2)
        .codebook_size(4)
        .seed(3)
        .fit(&data, 12, 4)
        .unwrap();
    let base = model.encode(&data, 12).unwrap();
    let mut full = model.encode_unique(&data, 12).unwrap();
    full.as_chunks_mut::<3>().0.iter_mut().for_each(|row| row[2] = 999);
    assert_eq!(model.decode(&base, 12).unwrap(), model.decode(&full, 12).unwrap());
    assert!(model.decode(&base, 11).is_err() && model.decode(&[0i32; 48], 12).is_err());
    assert!(model.decode(&[], 0).unwrap().is_empty() && model.decode(&[0], 0).is_err());
}

#[test]
fn to_prefix_tokens_format_and_validation() {
    let codes = [42, 17, 9, 0, 1, 2, 3, 4];
    assert_eq!(
        to_prefix_tokens(&codes, 2, 4, 3, "sid", false).unwrap()[0],
        vec!["sid_0_42", "sid_1_42_17", "sid_2_42_17_9"]
    );
    let full = to_prefix_tokens(&codes, 2, 4, 3, "sid", true).unwrap();
    assert_eq!(
        full[0],
        vec!["sid_0_42", "sid_1_42_17", "sid_2_42_17_9", "sid_s_42_17_9_0"]
    );
    assert_eq!(full[1][3], "sid_s_1_2_3_4");
    assert!(
        to_prefix_tokens(&codes, 2, 4, 0, "sid", false).is_err()
            && to_prefix_tokens(&codes, 2, 2, 3, "sid", false).is_err()
    );
    assert!(
        to_prefix_tokens(&codes[..6], 2, 3, 3, "sid", true).is_err()
            && to_prefix_tokens(&codes[..5], 2, 3, 3, "sid", false).is_err()
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_registry_round_trip_legacy_and_validation() {
    let v = [1.0f32, 0.0, 0.0, 0.0];
    let data: Vec<f32> = [v, v, v, [0.0, 1.0, 0.0, 0.0]].into_iter().flatten().collect();
    let mut model = RqKMeans::new()
        .n_levels(2)
        .codebook_size(4)
        .seed(7)
        .fit(&data, 4, 4)
        .unwrap();
    let first = model
        .assign_unique_codes(&["k1".into(), "k2".into()], &data[..8])
        .unwrap();
    let json1 = serde_json::to_string(&model).unwrap();
    assert_eq!(json1, serde_json::to_string(&model).unwrap());
    let mut restored: RqKMeansModel = serde_json::from_str(&json1).unwrap();
    assert_eq!(
        (restored.assigned_count(), restored.get_assigned_code("k1")),
        (2, Some(&first[..3]))
    );
    let next = restored.assign_unique_codes(&["k3".into()], &data[..4]).unwrap();
    assert_eq!((&next[..2], next[2]), (&first[..2], 2));

    let mut legacy_val: serde_json::Value = serde_json::from_str(&json1).unwrap();
    for f in ["next_suffix_by_prefix", "assigned_codes"] {
        legacy_val.as_object_mut().unwrap().remove(f);
    }
    let legacy: RqKMeansModel = serde_json::from_value(legacy_val).unwrap();
    assert_eq!((legacy.assigned_count(), legacy.get_assigned_code("k1")), (0, None));

    let mutations: Vec<fn(&mut RqKMeansModel, &[i32])> = vec![
        |m, _| {
            m.next_suffix_by_prefix.insert(vec![0], 1);
        },
        |m, _| {
            m.next_suffix_by_prefix.insert(vec![0, 0], -1);
        },
        |m, _| {
            m.next_suffix_by_prefix.insert(vec![0, 99], 1);
        },
        |m, _| {
            m.assigned_codes.insert(String::new(), vec![0, 0, 0]);
        },
        |m, _| {
            m.assigned_codes.insert("x".into(), vec![0, 0]);
        },
        |m, _| {
            m.assigned_codes.insert("x".into(), vec![0, 99, 0]);
        },
        |m, _| {
            m.next_suffix_by_prefix.clear();
        },
        |m, f| {
            m.next_suffix_by_prefix.insert(f[..2].to_vec(), f[2]);
        },
    ];
    for mutate in mutations {
        let mut bad = restored.clone();
        mutate(&mut bad, &first);
        assert!(bad.validate().is_err());
    }
    let mut bad_json: serde_json::Value = serde_json::from_str(&json1).unwrap();
    bad_json["assigned_codes"] = serde_json::json!([["bad", [0, 0, -1]]]);
    assert!(serde_json::from_value::<RqKMeansModel>(bad_json).is_err());
}
