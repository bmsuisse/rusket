//! Criterion benchmarks for collaborative filtering, graph, and factorization recommenders.

use criterion::{Criterion, criterion_group, criterion_main};
use rusket::data::CsrMatrix;
use rusket::math::rng::XorShift64;
use rusket::recommend::{
    Als, AlsSolver, Bpr, Ease, Elsa, Fm, FunkSvd, Gfcf, Knn, KnnMode, LightGcn, Nmf, Rp3Beta, Sansa,
};
use std::hint::black_box;

fn synthetic_csr(n_users: usize, n_items: usize, nnz_per_user: usize, seed: u64) -> CsrMatrix {
    let mut rng = XorShift64::new(seed);
    let n_clusters = 8usize;
    let mut rows = Vec::with_capacity(n_users * nnz_per_user);
    let mut cols = Vec::with_capacity(n_users * nnz_per_user);
    let mut vals = Vec::with_capacity(n_users * nnz_per_user);

    let items_per_cluster = (n_items / n_clusters).max(1);
    for u in 0..n_users {
        let c = u % n_clusters;
        let base = c * items_per_cluster;
        for _ in 0..nnz_per_user {
            let item = if rng.next_f32() < 0.75 {
                base + (rng.next_u64() as usize % items_per_cluster)
            } else {
                rng.next_u64() as usize % n_items
            };
            rows.push(u as i32);
            cols.push(item.min(n_items - 1) as i32);
            vals.push(1.0f32 + rng.next_f32() * 4.0);
        }
    }
    CsrMatrix::from_coo(&rows, &cols, &vals, n_users, n_items).unwrap()
}

fn bench_recommenders(c: &mut Criterion) {
    let csr = synthetic_csr(400, 300, 15, 42);
    let view = csr.as_view();

    let mut group = c.benchmark_group("recommenders/400x300");
    group.sample_size(10);

    for (name, solver) in [
        ("als_cg", AlsSolver::Cg),
        ("als_cholesky", AlsSolver::Cholesky),
        ("als_eals", AlsSolver::Eals),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                black_box(
                    Als::new()
                        .factors(16)
                        .iterations(5)
                        .solver(solver)
                        .seed(42)
                        .fit(black_box(&view))
                        .unwrap(),
                )
            });
        });
    }

    group.bench_function("bpr", |b| {
        b.iter(|| {
            black_box(
                Bpr::new()
                    .factors(16)
                    .iterations(10)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("ease", |b| {
        b.iter(|| black_box(Ease::new().regularization(100.0).fit(black_box(&view)).unwrap()));
    });

    group.bench_function("rp3beta", |b| {
        b.iter(|| {
            black_box(
                Rp3Beta::new()
                    .alpha(0.85)
                    .beta(0.4)
                    .top_k(50)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("elsa", |b| {
        b.iter(|| {
            black_box(
                Elsa::new()
                    .factors(16)
                    .iterations(3)
                    .batch_size(128)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("sansa", |b| {
        b.iter(|| {
            black_box(
                Sansa::new()
                    .l2(100.0)
                    .density(0.1)
                    .target_nnz_per_row(32)
                    .refinement_steps(2)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("gfcf", |b| {
        b.iter(|| {
            black_box(
                Gfcf::new()
                    .factors(16)
                    .alpha(0.5)
                    .n_iter(2)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("funksvd", |b| {
        b.iter(|| {
            black_box(
                FunkSvd::new()
                    .factors(16)
                    .iterations(10)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("item_knn", |b| {
        b.iter(|| black_box(Knn::new(KnnMode::Item).k(50).fit(black_box(&view)).unwrap()));
    });

    group.bench_function("nmf", |b| {
        b.iter(|| {
            black_box(
                Nmf::new()
                    .factors(16)
                    .iterations(10)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    group.bench_function("lightgcn", |b| {
        b.iter(|| {
            black_box(
                LightGcn::new()
                    .factors(16)
                    .n_layers(2)
                    .iterations(5)
                    .seed(42)
                    .fit(black_box(&view))
                    .unwrap(),
            )
        });
    });

    let y: Vec<f32> = (0..400).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    group.bench_function("fm", |b| {
        b.iter(|| {
            black_box(
                Fm::new()
                    .factors(8)
                    .iterations(5)
                    .seed(42)
                    .fit(black_box(&view), black_box(&y))
                    .unwrap(),
            )
        });
    });

    group.finish();
}

criterion_group!(benches, bench_recommenders);
criterion_main!(benches);
