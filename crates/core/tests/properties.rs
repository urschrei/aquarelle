//! Property-based tests (Hegel).

use aquarelle_core::rrng::RRng;
use aquarelle_core::simplex::{Fbm, Simplex, grid};
use hegel::TestCase;
use hegel::generators as gs;

fn finite() -> impl hegel::generators::PrintableGenerator<f64> {
    gs::floats::<f64>().allow_nan(false).allow_infinity(false)
}

// ---- R's generator -----------------------------------------------------

/// `unif_rand()` is documented by R to lie in the open interval (0, 1).
#[hegel::test(test_cases = 2000)]
fn unif_rand_is_in_open_unit_interval(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let n = tc.draw(gs::integers::<usize>().max_value(2000));
    let mut g = RRng::new(seed);
    for _ in 0..n {
        let u = g.unif_rand();
        assert!(u > 0.0 && u < 1.0, "{u}");
    }
}

/// A seed fixes the stream: the documented purpose of `set.seed()`.
#[hegel::test(test_cases = 2000)]
fn same_seed_gives_same_stream(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let n = tc.draw(gs::integers::<usize>().max_value(1500));
    let (mut a, mut b) = (RRng::new(seed), RRng::new(seed));
    for _ in 0..n {
        assert_eq!(a.next_u32(), b.next_u32());
    }
}

/// `runif(1, 0, 1)` and `unif_rand()` are the same draw.
#[hegel::test(test_cases = 2000)]
fn runif_unit_agrees_with_unif_rand(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let (mut a, mut b) = (RRng::new(seed), RRng::new(seed));
    for _ in 0..50 {
        assert_eq!(a.runif(0.0, 1.0), b.unif_rand());
    }
}

/// `runif(1, min, max)` lies in `[min, max]` for finite `min <= max`.
#[hegel::test(test_cases = 3000)]
fn runif_stays_within_bounds(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let a = tc.draw(finite());
    let b = tc.draw(finite());
    let (min, max) = if a <= b { (a, b) } else { (b, a) };
    tc.assume((max - min).is_finite());
    let x = RRng::new(seed).runif(min, max);
    assert!(min <= x && x <= max, "{x} not in [{min}, {max}]");
}

/// `runif(1, a, a)` is documented to return `a`.
#[hegel::test(test_cases = 2000)]
fn runif_with_equal_bounds_returns_bound(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let a = tc.draw(finite());
    let mut g = RRng::new(seed);
    assert_eq!(g.runif(a, a).to_bits(), a.to_bits());
}

/// `runif()` gives `NaN` for reversed or non-finite bounds.
#[hegel::test(test_cases = 2000)]
fn runif_rejects_invalid_bounds(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let a = tc.draw(gs::floats::<f64>());
    let b = tc.draw(gs::floats::<f64>());
    tc.assume(!(a.is_finite() && b.is_finite() && a <= b));
    assert!(RRng::new(seed).runif(a, b).is_nan());
}

/// `R_unif_index(dn)` is a whole number in `[0, dn)`, or 0 for `dn <= 0`.
#[hegel::test(test_cases = 3000)]
fn unif_index_is_whole_and_below_n(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    // R uses doubles up to 2^52 as sample sizes (R_XLEN_T_MAX is below that).
    let dn = tc.draw(
        gs::floats::<f64>()
            .allow_nan(false)
            .max_value(4_503_599_627_370_496.0),
    );
    let v = RRng::new(seed).unif_index(dn);
    if dn <= 0.0 {
        assert_eq!(v, 0.0);
    } else {
        assert_eq!(v, v.floor());
        assert!(0.0 <= v && v < dn, "{v} not in [0, {dn})");
    }
}

/// `sample.int(n, 1)` lies in `1..=n`.
#[hegel::test(test_cases = 3000)]
fn sample_int_is_between_one_and_n(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let n = tc.draw(gs::integers::<i32>().min_value(1));
    let k = RRng::new(seed).sample_int(n);
    assert!((1..=n).contains(&k));
}

// ---- Simplex noise -----------------------------------------------------

/// `SetSeed()` shuffles 0..=255: the table stays a permutation.
#[hegel::test(test_cases = 3000)]
fn permutation_is_a_permutation(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let mut p = Simplex::new(seed).permutation().to_vec();
    p.sort_unstable();
    assert!(p.iter().enumerate().all(|(i, &v)| usize::from(v) == i));
}

/// Simplex noise lies in [-1, 1].
#[hegel::test(test_cases = 5000)]
fn simplex_is_bounded(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let x = tc.draw(gs::floats::<f64>().min_value(-1e6).max_value(1e6));
    let y = tc.draw(gs::floats::<f64>().min_value(-1e6).max_value(1e6));
    let v = Simplex::new(seed).get(x, y, 1.0);
    assert!((-1.0..=1.0).contains(&v), "{v}");
}

/// Fractal noise is scaled back into [-1, 1] for any gain in [0, 1].
#[hegel::test(test_cases = 3000)]
fn fbm_is_bounded(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let fbm = Fbm {
        octaves: tc.draw(gs::integers::<u32>().min_value(1).max_value(12)),
        lacunarity: tc.draw(gs::floats::<f64>().min_value(1.0).max_value(4.0)),
        gain: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)),
    };
    let x = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let y = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let v = Simplex::new(seed).get_fbm(x, y, 1.0, &fbm);
    assert!((-1.0..=1.0).contains(&v), "{v}");
}

/// With gain 0 later octaves have no amplitude, so any number of octaves
/// gives the first octave alone.
#[hegel::test(test_cases = 2000)]
fn fbm_with_zero_gain_is_first_octave(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let octaves = tc.draw(gs::integers::<u32>().min_value(1).max_value(12));
    let x = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let y = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let s = Simplex::new(seed);
    let many = Fbm {
        octaves,
        lacunarity: 2.0,
        gain: 0.0,
    };
    let one = Fbm {
        octaves: 1,
        lacunarity: 2.0,
        gain: 0.0,
    };
    assert_eq!(s.get_fbm(x, y, 1.0, &many), s.get_fbm(x, y, 1.0, &one));
}

/// Frequency scales coordinates: noise at `(x, y)` and frequency `f` is
/// noise at `(x f, y f)` and frequency 1.
#[hegel::test(test_cases = 2000)]
fn frequency_scales_coordinates(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let f = tc.draw(gs::floats::<f64>().min_value(1e-4).max_value(10.0));
    let x = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let y = tc.draw(gs::floats::<f64>().min_value(-1e4).max_value(1e4));
    let s = Simplex::new(seed);
    assert_eq!(s.get(x, y, f), s.get(x * f, y * f, 1.0));
}

/// Cell `(i, j)` of a grid is the noise at `x = j`, `y = i`.
#[hegel::test(test_cases = 500)]
fn grid_samples_columns_as_x(tc: TestCase) {
    let seed = tc.draw(gs::integers::<i32>());
    let rows = tc.draw(gs::integers::<usize>().max_value(24));
    let cols = tc.draw(gs::integers::<usize>().max_value(24));
    let f = tc.draw(gs::floats::<f64>().min_value(1e-3).max_value(1.0));
    let fractal = tc.draw(gs::booleans());
    let fbm = Fbm {
        octaves: 4,
        lacunarity: 2.0,
        gain: 0.5,
    };
    let g = grid(rows, cols, seed, f, fractal.then_some(&fbm)).unwrap();
    assert_eq!(g.len(), rows * cols);
    let s = Simplex::new(seed);
    for i in 0..rows {
        for j in 0..cols {
            let want = if fractal {
                s.get_fbm(j as f64, i as f64, f, &fbm)
            } else {
                s.get(j as f64, i as f64, f)
            };
            assert_eq!(g[i * cols + j], want);
        }
    }
}
