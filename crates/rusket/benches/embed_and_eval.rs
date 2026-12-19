//! Criterion benchmarks for PCA, IncrementalPca, ANN index, PaCMAP, and Pipeline RRF scoring.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rusket::embed::{AnnIndex, DistanceMetric, IncrementalPca, PacmapConfig, Pca, pacmap_fit};
use rusket::evaluation::pipeline::{MergeStrategy, RetrieverFactors, pipeline_batch_recommend};
use rusket::math::rng::XorShift64;
use rusket::math::scoring::ScoreBiases;
use std::hint::black_box;

fn synthetic_dense(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    (0..n * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

fn bench_pca(c: &mut Criterion) {
    let mut group = c.benchmark_group("embed/pca");
    group.sample_size(10);

    for &(label, n, d, k) in &[
        ("1k_20", 1_000usize, 20usize, 10usize),
        ("10k_50", 10_000, 50, 16),
        ("50k_100", 50_000, 100, 16),
    ] {
        let data = synthetic_dense(n, d, 42);
        group.bench_with_input(BenchmarkId::from_parameter(label), &data, |b, mat| {
            b.iter(|| black_box(Pca::new(k).seed(42).fit(black_box(mat), n, d).unwrap()));
        });
    }
    group.finish();

    let (n, d) = (10_000usize, 50usize);
    let data = synthetic_dense(n, d, 99);
    let batch = 2_000;
    c.bench_function("embed/incremental_pca_10k_50", |b| {
        b.iter(|| {
            let mut ipca = IncrementalPca::new(16, d).unwrap();
            for start in (0..n).step_by(batch) {
                let end = (start + batch).min(n);
                ipca.partial_fit(&data[start * d..end * d], end - start, d).unwrap();
            }
            black_box(ipca)
        });
    });
}

fn bench_ann(c: &mut Criterion) {
    let (n, d) = (1_000usize, 32usize);
    let n_queries = 100usize;
    let data = synthetic_dense(n, d, 7);
    let queries = &data[..n_queries * d];

    let mut group = c.benchmark_group("embed/ann_1k_32");
    group.sample_size(10);

    for (name, metric) in [
        ("euclidean", DistanceMetric::Euclidean),
        ("cosine", DistanceMetric::Cosine),
        ("inner_product", DistanceMetric::InnerProduct),
    ] {
        group.bench_function(format!("build_query_{name}"), |b| {
            b.iter(|| {
                let idx = AnnIndex::build(black_box(&data), n, d, 12, 8, metric, 42).unwrap();
                black_box(idx.kneighbors(black_box(queries), n_queries, 10, Some(64)).unwrap())
            });
        });
    }
    group.finish();
}

fn bench_pacmap(c: &mut Criterion) {
    let (n, d) = (250usize, 16usize);
    let data = synthetic_dense(n, d, 55);
    let cfg = PacmapConfig {
        n_components: 2,
        n_neighbors: 10,
        num_iters: 30,
        seed: 42,
        ..PacmapConfig::default()
    };

    let mut group = c.benchmark_group("embed/pacmap");
    group.sample_size(10);
    group.bench_function("250x16_30iters", |b| {
        b.iter(|| black_box(pacmap_fit(black_box(&data), n, d, &cfg, None).unwrap()));
    });
    group.finish();
}

fn bench_pipeline_rrf(c: &mut Criterion) {
    let (n_users, n_items, k_factors) = (2_000usize, 1_000usize, 32usize);
    let uf1 = synthetic_dense(n_users, k_factors, 1);
    let itf1 = synthetic_dense(n_items, k_factors, 2);
    let uf2 = synthetic_dense(n_users, k_factors, 3);
    let itf2 = synthetic_dense(n_items, k_factors, 4);

    let r1 = RetrieverFactors {
        user_factors: &uf1,
        item_factors: &itf1,
        n_items,
        k_factors,
        biases: ScoreBiases::default(),
    };
    let r2 = RetrieverFactors {
        user_factors: &uf2,
        item_factors: &itf2,
        n_items,
        k_factors,
        biases: ScoreBiases::default(),
    };

    let mut group = c.benchmark_group("eval/pipeline");
    group.sample_size(10);
    group.bench_function("rrf_2000x1000_k10", |b| {
        b.iter(|| {
            black_box(
                pipeline_batch_recommend(
                    &[r1, r2],
                    n_users,
                    None,
                    10,
                    50,
                    MergeStrategy::Rrf { k: 60.0 },
                    None,
                    None,
                    None,
                    256,
                )
                .unwrap(),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, bench_pca, bench_ann, bench_pacmap, bench_pipeline_rrf);
criterion_main!(benches);
