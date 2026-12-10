//! Property-based tests (Hegel).

use aquarelle_core::hachure;
use aquarelle_core::hachure::Field;
use aquarelle_core::hachure::Trace;
use aquarelle_core::rrng::RRng;
use aquarelle_core::rstats::Spline;
use aquarelle_core::simplex;
use aquarelle_core::simplex::Fbm;
use aquarelle_core::simplex::Simplex;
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
    let g = simplex::grid(rows, cols, seed, f, fractal.then_some(&fbm)).unwrap();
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

// ---- Spline -------------------------------------------------------------

fn knots(tc: &TestCase, min: usize) -> (Vec<f64>, Vec<f64>) {
    let n = tc.draw(gs::integers::<usize>().min_value(min).max_value(12));
    let mut x = Vec::with_capacity(n);
    let mut at = tc.draw(gs::floats::<f64>().min_value(-100.0).max_value(100.0));
    for _ in 0..n {
        x.push(at);
        at += tc.draw(gs::floats::<f64>().min_value(0.01).max_value(10.0));
    }
    let y = (0..n)
        .map(|_| tc.draw(gs::floats::<f64>().min_value(-1e3).max_value(1e3)))
        .collect();
    (x, y)
}

/// The spline passes exactly through every knot evaluated on its own,
/// except the second: R starts in the first interval and keeps it while the
/// point lies in it, ends included, so the second knot is reached from the
/// first and is only close (R gives 1.1e-16 for 0 at x = 2 in
/// `spline(c(0, 2, 3), c(1, 0, 0), xout = 2)`).
#[hegel::test(test_cases = 1000)]
fn spline_passes_through_its_knots(tc: TestCase) {
    let (x, y) = knots(&tc, 1);
    let spline = Spline::fmm(&x, &y).unwrap();
    for (k, (xi, yi)) in x.iter().zip(&y).enumerate() {
        let got = spline.eval(&[*xi]).unwrap()[0];
        if k == 1 {
            let scale = 1.0 + y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!((got - yi).abs() <= 1e-9 * scale);
        } else {
            assert_eq!(got, *yi);
        }
    }
}

/// Two knots give a straight line; the end conditions of FMM reproduce
/// any cubic through four or more knots.
#[hegel::test(test_cases = 1000)]
fn spline_reproduces_cubics(tc: TestCase) {
    let (x, _) = knots(&tc, 4);
    let c: Vec<f64> = (0..4)
        .map(|_| tc.draw(gs::floats::<f64>().min_value(-2.0).max_value(2.0)))
        .collect();
    let f = |t: f64| c[0] + t * (c[1] + t * (c[2] + t * c[3]));
    let y: Vec<f64> = x.iter().map(|&t| f(t)).collect();
    let spline = Spline::fmm(&x, &y).unwrap();
    let t = tc.draw(
        gs::floats::<f64>()
            .min_value(x[0])
            .max_value(x[x.len() - 1]),
    );
    let got = spline.eval(&[t]).unwrap()[0];
    let scale = 1.0 + y.iter().fold(0.0_f64, |m, v| m.max(v.abs())) + f(t).abs();
    assert!((got - f(t)).abs() <= 1e-6 * scale, "{got} vs {}", f(t));
}

/// Evaluating points one at a time or together gives the same values when
/// no point falls on a knot (only there does R's kept interval matter).
#[hegel::test(test_cases = 1000)]
fn spline_eval_is_pointwise_between_knots(tc: TestCase) {
    let (x, y) = knots(&tc, 2);
    let spline = Spline::fmm(&x, &y).unwrap();
    let u: Vec<f64> = (0..8)
        .map(|_| {
            tc.draw(
                gs::floats::<f64>()
                    .min_value(x[0] - 5.0)
                    .max_value(x[x.len() - 1] + 5.0),
            )
        })
        .collect();
    tc.assume(u.iter().all(|v| !x.contains(v)));
    let together = spline.eval(&u).unwrap();
    for (k, v) in u.iter().enumerate() {
        assert_eq!(
            spline.eval(&[*v]).unwrap()[0].to_bits(),
            together[k].to_bits()
        );
    }
}

// ---- Hachure lines --------------------------------------------------------

/// The block of `separation` cells holding `(x, y)`, as R's `block_index()`.
fn block(x: f64, y: f64, separation: f64, rows: usize, cols: usize) -> (i64, i64) {
    let (br, bc) = (
        (rows as f64 / separation).ceil(),
        (cols as f64 / separation).ceil(),
    );
    let row = (br - (y / separation).floor()).min(br).max(1.0);
    let col = ((x / separation).floor() + 1.0).min(bc);
    (row as i64, col as i64)
}

/// Lines stay on the grid, take steps of `step` down the field, are at least
/// `min_steps` and at most `max_steps` long, and keep out of the blocks of
/// the lines placed before them.
#[hegel::test(test_cases = 1000)]
fn hachure_lines_keep_apart(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(16));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(16));
    let n = rows * cols;
    let mut slope = Vec::with_capacity(n);
    let (mut dx, mut dy) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let flat = tc.draw(gs::booleans());
        slope.push(if flat { f64::NAN } else { 10.0 });
        let a = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(6.3));
        dx.push(a.cos());
        dy.push(a.sin());
    }
    let field = Field {
        slope: &slope,
        dx: &dx,
        dy: &dy,
        rows,
        cols,
    };
    let trace = Trace {
        separation: tc.draw(gs::floats::<f64>().min_value(0.3).max_value(5.0)),
        step: tc.draw(gs::floats::<f64>().min_value(0.05).max_value(2.0)),
        max_steps: tc.draw(gs::integers::<usize>().max_value(300)),
        min_steps: tc.draw(gs::integers::<usize>().min_value(1).max_value(5)),
    };
    let seeds = tc.draw(gs::integers::<usize>().max_value(40));
    let (mut sx, mut sy) = (Vec::new(), Vec::new());
    for _ in 0..seeds {
        let x = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(cols as f64));
        let y = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(rows as f64));
        tc.assume(x < cols as f64 && y < rows as f64);
        sx.push(x);
        sy.push(y);
    }
    let lines = hachure::hachure_lines(&field, &sx, &sy, trace).unwrap();
    let mut taken = std::collections::HashSet::new();
    let mut i = 0;
    while i < lines.x.len() {
        let id = lines.line[i];
        let mut j = i;
        while j < lines.x.len() && lines.line[j] == id {
            j += 1;
        }
        let steps = j - i;
        assert!(steps >= trace.min_steps && steps <= trace.max_steps);
        let mut mine = std::collections::HashSet::new();
        for k in i..j {
            assert!(lines.xend[k] >= 0.0 && lines.xend[k] < cols as f64);
            assert!(lines.yend[k] >= 0.0 && lines.yend[k] < rows as f64);
            let len = (lines.xend[k] - lines.x[k]).hypot(lines.yend[k] - lines.y[k]);
            assert!((len - trace.step).abs() <= 1e-9 * trace.step.max(1.0));
            if k + 1 < j {
                assert_eq!(
                    (lines.xend[k], lines.yend[k]),
                    (lines.x[k + 1], lines.y[k + 1])
                );
            }
            mine.insert(block(lines.x[k], lines.y[k], trace.separation, rows, cols));
            mine.insert(block(
                lines.xend[k],
                lines.yend[k],
                trace.separation,
                rows,
                cols,
            ));
        }
        assert!(mine.is_disjoint(&taken));
        taken.extend(mine);
        i = j;
    }
}
