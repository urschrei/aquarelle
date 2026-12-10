//! The kernels that aquarelle's Python side calls, at the sizes of a
//! figure about 7 inches wide at 200 dpi, each on one thread. Resampling
//! is also measured on the default number of threads.

use std::hint;

use aquarelle_core::composite;
use aquarelle_core::composite::Image;
use aquarelle_core::distance;
use aquarelle_core::distance::Mask;
use aquarelle_core::hachure;
use aquarelle_core::hachure::Field;
use aquarelle_core::hachure::Trace;
use aquarelle_core::parallel;
use aquarelle_core::resample;
use aquarelle_core::resample::Grid;
use aquarelle_core::simplex;
use aquarelle_core::simplex::Fbm;
use aquarelle_core::simplex::Spec;
use aquarelle_core::spline::Spline;
use criterion::Criterion;

const ROWS: usize = 800;
const COLS: usize = 1400;

fn bench_simplex(c: &mut Criterion) {
    // As the Python side asks for grain: four octaves, normalised.
    let fractal = Spec {
        rows: ROWS,
        cols: COLS,
        seed: 1929,
        frequency: 1.0 / 40.0,
        fbm: Some(Fbm {
            octaves: 4,
            ..Fbm::default()
        }),
        normalise: true,
    };
    let plain = Spec {
        fbm: None,
        ..fractal
    };
    let mut group = c.benchmark_group("simplex");
    group.sample_size(10);
    group.bench_function("fbm4", |b| {
        b.iter(|| simplex::grids(hint::black_box(&[fractal]), 1).unwrap())
    });
    group.bench_function("none", |b| {
        b.iter(|| simplex::grids(hint::black_box(&[plain]), 1).unwrap())
    });
    group.finish();
}

fn bench_distance(c: &mut Criterion) {
    // Discs of a few sizes: the outline of shapes, as the washes give it.
    let centres = [
        (200.0, 300.0, 90.0),
        (500.0, 900.0, 150.0),
        (650.0, 200.0, 40.0),
    ];
    let cells: Vec<bool> = (0..ROWS * COLS)
        .map(|k| {
            let (row, col) = ((k / COLS) as f64, (k % COLS) as f64);
            centres
                .iter()
                .any(|&(y, x, radius)| (row - y).hypot(col - x) < radius)
        })
        .collect();
    let mask = Mask {
        cells: &cells,
        rows: ROWS,
        cols: COLS,
    };
    let mut group = c.benchmark_group("distance");
    group.sample_size(10);
    group.bench_function("discs", |b| {
        b.iter(|| distance::distances(hint::black_box(&[mask]), 1).unwrap())
    });
    group.finish();
}

fn bench_composite(c: &mut Criterion) {
    let paint: Vec<Vec<u8>> = (0..4u32)
        .map(|k| {
            (0..600 * 1000 * 4)
                .map(|i: u32| (i.wrapping_mul(2_654_435_761).wrapping_add(k) >> 24) as u8)
                .collect()
        })
        .collect();
    let images: Vec<Image> = paint
        .iter()
        .enumerate()
        .map(|(k, rgba)| Image {
            rgba,
            rows: 600,
            cols: 1000,
            row: 50 * k,
            col: 100 * k,
        })
        .collect();
    c.bench_function("composite/four", |b| {
        b.iter(|| composite::over(hint::black_box(&images), ROWS, COLS, 1).unwrap())
    });
}

fn bench_resample(c: &mut Criterion) {
    // A DEM four times finer than the page: the kernel is eight taps wide.
    let (rows, cols) = (ROWS, COLS);
    let z: Vec<f64> = (0..rows * cols)
        .map(|k| ((k % cols) as f64 * 0.01).sin() * ((k / cols) as f64 * 0.013).cos() * 300.0)
        .collect();
    let (out_rows, out_cols) = (rows / 4, cols / 4);
    let n = out_rows * out_cols;
    let px: Vec<f64> = (0..n).map(|k| (k % out_cols) as f64 * 4.0 + 2.0).collect();
    let py: Vec<f64> = (0..n).map(|k| (k / out_cols) as f64 * 4.0 + 2.0).collect();
    let mut out = vec![0.0; n];
    for (name, threads) in [
        ("resample/quarter", 1),
        ("resample/quarter-threads", parallel::default_threads()),
    ] {
        c.bench_function(name, |b| {
            b.iter(|| {
                let grid = Grid {
                    z: hint::black_box(&z),
                    rows,
                    cols,
                };
                resample::bilinear(grid, &px, &py, 0.25, 0.25, threads, &mut out);
            })
        });
    }
}

fn bench_hachure(c: &mut Criterion) {
    // A dome: lines run outward from the middle.
    let (rows, cols) = (400, 700);
    let (cy, cx) = (rows as f64 / 2.0, cols as f64 / 2.0);
    let mut slope = vec![0.0; rows * cols];
    let mut dx = vec![0.0; rows * cols];
    let mut dy = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let (x, y) = (col as f64 + 0.5 - cx, cy - (row as f64 + 0.5));
            let d = x.hypot(y).max(1e-9);
            slope[row * cols + col] = if d < 5.0 { f64::NAN } else { d / 10.0 };
            dx[row * cols + col] = x / d;
            dy[row * cols + col] = y / d;
        }
    }
    let field = Field {
        slope: &slope,
        dx: &dx,
        dy: &dy,
        rows,
        cols,
    };
    let seeds: Vec<(f64, f64)> = (0..rows / 3)
        .flat_map(|i| (0..cols / 3).map(move |j| (j as f64 * 3.0 + 1.0, i as f64 * 3.0 + 1.0)))
        .collect();
    let (sx, sy): (Vec<f64>, Vec<f64>) = seeds.into_iter().unzip();
    let trace = Trace {
        separation: 3.0,
        step: 0.5,
        max_steps: 2000,
        min_steps: 4,
    };
    c.bench_function("hachure/dome", |b| {
        b.iter(|| hachure::hachure_lines(hint::black_box(&field), &sx, &sy, trace).unwrap())
    });
}

fn bench_spline(c: &mut Criterion) {
    let x: Vec<f64> = (0..1000).map(|k| k as f64).collect();
    let y: Vec<f64> = x.iter().map(|v| (v * 0.1).sin()).collect();
    let xout: Vec<f64> = (0..1_000_000).map(|k| k as f64 * 0.000_999).collect();
    let spline = Spline::fmm(&x, &y).unwrap();
    c.bench_function("spline/eval", |b| {
        b.iter(|| spline.eval(hint::black_box(&xout)).unwrap())
    });
}

criterion::criterion_group!(
    kernels,
    bench_simplex,
    bench_distance,
    bench_composite,
    bench_resample,
    bench_hachure,
    bench_spline
);
criterion::criterion_main!(kernels);
