//! Property-based tests (Hegel).

use aquarelle_core::brush::{LinePoint, Stroke, stroke_field};
use aquarelle_core::kernels::{Paint, Wash, r_pow};
use aquarelle_core::raster::{is_clockwise, proximity, rasterise, to_pixels};
use aquarelle_core::rrng::RRng;
use aquarelle_core::rstats::Spline;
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

// ---- Rasterisation -----------------------------------------------------

/// Even-odd test of cell `col`'s centre on the line `py`, by counting the
/// edges that cross that line at or before the cell. An edge covers
/// `[ymin, ymax)`, and a crossing at `x` counts from cell `floor(x + 0.5)`:
/// GDAL's rule, in which the sum rounds, so a crossing up to an ulp left of
/// a centre can count as on it.
fn inside_even_odd(rings: &[Vec<(f64, f64)>], col: usize, py: f64) -> bool {
    let mut inside = false;
    for ring in rings {
        let n = ring.len();
        for i in 0..n {
            let (xa, ya) = ring[if i == 0 { n - 1 } else { i - 1 }];
            let (xb, yb) = ring[i];
            let (y1, y2, x1, x2) = if ya < yb {
                (ya, yb, xa, xb)
            } else {
                (yb, ya, xb, xa)
            };
            if y1 == y2 || !(py >= y1 && py < y2) {
                continue;
            }
            let x = (py - y1) * (x2 - x1) / (y2 - y1) + x1;
            if (x + 0.5).floor() <= col as f64 {
                inside = !inside;
            }
        }
    }
    inside
}

fn ring(tc: &TestCase, rows: usize, cols: usize) -> Vec<(f64, f64)> {
    let n = tc.draw(gs::integers::<usize>().min_value(3).max_value(9));
    (0..n)
        .map(|_| {
            let x = tc.draw(
                gs::floats::<f64>()
                    .min_value(-3.0)
                    .max_value(cols as f64 + 3.0),
            );
            let y = tc.draw(
                gs::floats::<f64>()
                    .min_value(-3.0)
                    .max_value(rows as f64 + 3.0),
            );
            // A vertex on a row's centre line makes a horizontal edge there,
            // which GDAL fills by its own rule; that case is pinned elsewhere.
            tc.assume((y - y.floor() - 0.5).abs() > 1e-9);
            (x, y)
        })
        .collect()
}

/// A cell is filled exactly when its centre is inside the feature by the
/// even-odd rule, for any rings (self-intersecting or not).
#[hegel::test(test_cases = 3000)]
fn rasterise_fills_cells_whose_centres_are_inside(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(12));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(12));
    let k = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let rings: Vec<_> = (0..k).map(|_| ring(&tc, rows, cols)).collect();
    let mask = rasterise(std::slice::from_ref(&rings), rows, cols).unwrap();
    for r in 0..rows {
        for c in 0..cols {
            let want = inside_even_odd(&rings, c, r as f64 + 0.5);
            assert_eq!(mask[r * cols + c], want, "cell ({r}, {c})");
        }
    }
}

/// Features are filled one by one, so the result is their union.
#[hegel::test(test_cases = 1000)]
fn rasterise_is_union_of_features(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(10));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(10));
    let a = vec![ring(&tc, rows, cols)];
    let b = vec![ring(&tc, rows, cols)];
    let both = rasterise(&[a.clone(), b.clone()], rows, cols).unwrap();
    let (ma, mb) = (
        rasterise(&[a], rows, cols).unwrap(),
        rasterise(&[b], rows, cols).unwrap(),
    );
    for i in 0..rows * cols {
        assert_eq!(both[i], ma[i] || mb[i]);
    }
}

/// A horizontal edge on a centre line, drawn right to left, fills the cells
/// whose centres it spans; drawn left to right, it does not (GDAL's rule).
#[test]
fn rasterise_horizontal_edge_rule() {
    // A degenerate ring that runs along row 1's centre line and back.
    let there_and_back = vec![vec![(0.2, 1.5), (3.7, 1.5)]];
    let mask = rasterise(&[there_and_back], 3, 5).unwrap();
    let row1: Vec<bool> = mask[5..10].to_vec();
    assert_eq!(row1, vec![true, true, true, true, false]);
    assert!(mask[..5].iter().chain(&mask[10..]).all(|&v| !v));
}

/// Twice the signed area: positive for a counter-clockwise ring (y up).
fn shoelace(ring: &[(f64, f64)]) -> f64 {
    ring.windows(2)
        .map(|w| w[0].0 * w[1].1 - w[1].0 * w[0].1)
        .sum()
}

fn lattice_ring(tc: &TestCase, min: usize, max: usize) -> Vec<(f64, f64)> {
    let n = tc.draw(gs::integers::<usize>().min_value(min).max_value(max));
    let coord = || f64::from(tc.draw(gs::integers::<i32>().min_value(-1000).max_value(1000)));
    let mut ring: Vec<(f64, f64)> = (0..n).map(|_| (coord(), coord())).collect();
    ring.push(ring[0]);
    ring
}

/// A triangle is simple, so GDAL's turn test gives its true direction.
#[hegel::test(test_cases = 2000)]
fn is_clockwise_agrees_with_area_for_triangles(tc: TestCase) {
    let ring = lattice_ring(&tc, 3, 3);
    let area = shoelace(&ring);
    tc.assume(area != 0.0);
    assert_eq!(is_clockwise(&ring), area < 0.0);
}

/// Reversing a ring reverses its direction, whenever the ring has one: on a
/// lattice the arithmetic is exact, so only a zero area leaves it undecided.
#[hegel::test(test_cases = 2000)]
fn reversing_a_ring_reverses_its_direction(tc: TestCase) {
    let ring = lattice_ring(&tc, 2, 9);
    tc.assume(shoelace(&ring) != 0.0);
    let back: Vec<_> = ring.iter().rev().copied().collect();
    assert_ne!(is_clockwise(&ring), is_clockwise(&back));
}

/// GDAL turns every ring clockwise, so a ring and its reverse are filled
/// alike, even where an edge lies on a row of cell centres.
#[hegel::test(test_cases = 2000)]
fn rasterise_ignores_ring_direction(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(10));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(10));
    // Half-cell steps put vertices on cell edges and centre lines.
    let ring: Vec<_> = lattice_ring(&tc, 2, 8)
        .into_iter()
        .map(|(x, y)| ((x / 100.0).round() / 2.0, (y / 100.0).round() / 2.0))
        .collect();
    tc.assume(shoelace(&ring) != 0.0);
    let back: Vec<_> = ring.iter().rev().copied().collect();
    let fill = |r: &[(f64, f64)]| {
        let feature = vec![to_pixels(r, 0.0, rows as f64, 1.0, 1.0)];
        rasterise(&[feature], rows, cols).unwrap()
    };
    assert_eq!(fill(&ring), fill(&back));
}

/// A clockwise ring keeps its points; any other is reversed.
#[test]
fn to_pixels_turns_rings_clockwise() {
    let ccw = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 0.0)];
    let px = to_pixels(&ccw, 0.0, 1.0, 1.0, 1.0);
    // Reversed, then y flipped about the top of the grid.
    assert_eq!(px, vec![(0.0, 1.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]);
}

/// GDAL casts rows and crossings to C `int`; values beyond its range become
/// `i32::MIN` on x86-64, and so fill nothing or start at the first cell.
#[test]
fn rasterise_casts_as_c_does() {
    let square = |x0: f64, x1: f64, y0: f64, y1: f64| {
        vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    };
    let fill = |f| rasterise(&[f], 3, 4).unwrap();
    // The bottom row beyond int range: no rows at all.
    assert!(fill(square(0.0, 4.0, 0.0, 3e9)).iter().all(|&v| !v));
    // Both crossings beyond range: nothing.
    assert!(fill(square(-3e9, 3e9, 0.0, 3.0)).iter().all(|&v| !v));
    // The left crossing beyond range: from the first cell.
    let m = fill(square(-3e9, 2.0, 0.0, 3.0));
    for r in 0..3 {
        assert_eq!(&m[r * 4..r * 4 + 4], &[true, true, false, false]);
    }
    // The right crossing beyond range sorts first: the span runs from
    // i32::MIN to the left crossing, so only the first cell is filled.
    let m = fill(square(1.0, 3e9, 0.0, 3.0));
    for r in 0..3 {
        assert_eq!(&m[r * 4..r * 4 + 4], &[true, false, false, false]);
    }
}

// ---- Proximity ---------------------------------------------------------

fn mask(tc: &TestCase) -> (Vec<bool>, usize, usize) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(20));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(20));
    let p = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(0.5));
    let cells = (0..rows * cols)
        .map(|_| tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)) < p)
        .collect();
    (cells, rows, cols)
}

fn targets(mask: &[bool], cols: usize) -> Vec<(i64, i64)> {
    (0..mask.len())
        .filter(|&i| mask[i])
        .map(|i| ((i % cols) as i64, (i / cols) as i64))
        .collect()
}

/// Every proximity is the `f32` distance to an actual target cell, no less
/// than the exact nearest distance, and 0 exactly on targets.
#[hegel::test(test_cases = 2000)]
fn proximity_is_distance_to_some_target(tc: TestCase) {
    let (m, rows, cols) = mask(&tc);
    let t = targets(&m, cols);
    tc.assume(!t.is_empty());
    let prox = proximity(&m, rows, cols).unwrap();
    for i in 0..rows * cols {
        let (x, y) = ((i % cols) as i64, (i / cols) as i64);
        let d = prox[i].expect("every cell is reached when there is a target");
        let dists: Vec<f32> = t
            .iter()
            .map(|&(tx, ty)| (((tx - x).pow(2) + (ty - y).pow(2)) as f64).sqrt() as f32)
            .collect();
        let exact = dists.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(dists.contains(&d), "cell {i}: {d} is no target's distance");
        assert!(d >= exact, "cell {i}: {d} < {exact}");
        assert_eq!(d == 0.0, m[i]);
    }
}

/// With no target, no cell is reached.
#[hegel::test(test_cases = 200)]
fn proximity_without_targets_reaches_nothing(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().max_value(20));
    let cols = tc.draw(gs::integers::<usize>().max_value(20));
    let prox = proximity(&vec![false; rows * cols], rows, cols).unwrap();
    assert!(prox.iter().all(Option::is_none));
}

/// A single target gives the exact distance: nothing nearer can be missed.
#[hegel::test(test_cases = 1000)]
fn proximity_to_one_target_is_exact(tc: TestCase) {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(30));
    let cols = tc.draw(gs::integers::<usize>().min_value(1).max_value(30));
    let at = tc.draw(gs::integers::<usize>().max_value(rows * cols - 1));
    let mut m = vec![false; rows * cols];
    m[at] = true;
    let (tx, ty) = ((at % cols) as i64, (at / cols) as i64);
    let prox = proximity(&m, rows, cols).unwrap();
    for (i, &d) in prox.iter().enumerate() {
        let (x, y) = ((i % cols) as i64, (i / cols) as i64);
        let want = (((tx - x).pow(2) + (ty - y).pow(2)) as f64).sqrt() as f32;
        assert_eq!(d, Some(want));
    }
}

// ---- Paint and wash kernels --------------------------------------------

fn unit() -> impl hegel::generators::PrintableGenerator<f64> {
    gs::floats::<f64>().min_value(-1.0).max_value(1.0)
}

fn paint(tc: &TestCase) -> Paint {
    Paint {
        alpha: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)),
        pooling: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(5.0)),
        rim: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(5.0)),
        rim_width: tc.draw(gs::floats::<f64>().min_value(1e-6).max_value(1e3)),
        wobble: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(100.0)),
        granulation: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(5.0)),
    }
}

fn wash(tc: &TestCase) -> Wash {
    Wash {
        width: tc.draw(gs::floats::<f64>().min_value(1e-6).max_value(1e4)),
        alpha: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)),
        fade: tc.draw(gs::floats::<f64>().min_value(1e-3).max_value(10.0)),
        roughness: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)),
        granulation: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(5.0)),
    }
}

fn distance() -> impl hegel::generators::PrintableGenerator<f64> {
    gs::floats::<f64>().min_value(0.0).allow_nan(false)
}

/// Paint opacity lies in [0, 1] for any distances (including infinite) and
/// noise in [-1, 1].
#[hegel::test(test_cases = 5000)]
fn paint_alpha_is_an_opacity(tc: TestCase) {
    let p = paint(&tc);
    let (out, inside) = if tc.draw(gs::booleans()) {
        (tc.draw(distance()), 0.0)
    } else {
        (0.0, tc.draw(distance()))
    };
    let a = p.alpha(
        out,
        inside,
        tc.draw(unit()),
        tc.draw(unit()),
        tc.draw(unit()),
    );
    assert!((0.0..=1.0).contains(&a), "{a}");
}

/// Paint stops a cell or more beyond its edge.
#[hegel::test(test_cases = 3000)]
fn paint_is_clear_beyond_its_edge(tc: TestCase) {
    let p = paint(&tc);
    let (edge, pool, grain) = (tc.draw(unit()), tc.draw(unit()), tc.draw(unit()));
    let out = tc.draw(distance());
    tc.assume(out + p.wobble * edge >= 1.0);
    assert_eq!(p.alpha(out, 0.0, edge, pool, grain), 0.0);
}

/// Deep inside, with flat noise and no rim, paint has its typical opacity.
#[hegel::test(test_cases = 2000)]
fn paint_deep_inside_is_alpha(tc: TestCase) {
    let mut p = paint(&tc);
    p.rim = 0.0;
    let inside = tc.draw(gs::floats::<f64>().min_value(1.0).allow_nan(false));
    assert_eq!(p.alpha(0.0, inside, 0.0, 0.0, 0.0), p.alpha);
}

/// Wash opacity lies in [0, 1].
#[hegel::test(test_cases = 5000)]
fn wash_alpha_is_an_opacity(tc: TestCase) {
    let w = wash(&tc);
    let a = w.alpha(tc.draw(distance()), tc.draw(unit()), tc.draw(unit()));
    assert!((0.0..=1.0).contains(&a), "{a}");
}

/// A wash never darkens further from the shape.
#[hegel::test(test_cases = 5000)]
fn wash_fades_with_distance(tc: TestCase) {
    let w = wash(&tc);
    let (reach, grain) = (tc.draw(unit()), tc.draw(unit()));
    let a = tc.draw(distance());
    let b = tc.draw(distance());
    let (near, far) = if a <= b { (a, b) } else { (b, a) };
    assert!(w.alpha(near, reach, grain) >= w.alpha(far, reach, grain));
}

/// At the shape's edge, with flat noise, a wash has its peak opacity; at
/// its full reach and beyond, none.
#[hegel::test(test_cases = 3000)]
fn wash_runs_from_alpha_to_clear(tc: TestCase) {
    let w = wash(&tc);
    assert_eq!(w.alpha(0.0, 0.0, 0.0), w.alpha);
    let reach = tc.draw(unit());
    let beyond = tc.draw(gs::floats::<f64>().min_value(1.0).max_value(1e6));
    let local = (w.width * (1.0 + w.roughness * reach)).max(f64::EPSILON);
    assert_eq!(w.alpha(local * beyond, reach, tc.draw(unit())), 0.0);
}

/// R's `^` squares exactly and treats `x ^ 0` and `1 ^ y` as 1.
#[hegel::test(test_cases = 2000)]
fn r_pow_special_cases(tc: TestCase) {
    let x = tc.draw(finite());
    assert_eq!(r_pow(x, 2.0).to_bits(), (x * x).to_bits());
    assert_eq!(r_pow(x, 0.0), 1.0);
    assert_eq!(r_pow(1.0, tc.draw(finite())), 1.0);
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

// ---- Brush --------------------------------------------------------------

fn line(tc: &TestCase) -> Vec<LinePoint> {
    let n = tc.draw(gs::integers::<usize>().min_value(1).max_value(15));
    (0..n)
        .map(|i| {
            let a = tc.draw(
                gs::floats::<f64>()
                    .min_value(0.0)
                    .max_value(std::f64::consts::TAU),
            );
            LinePoint {
                s: i as f64 * 0.5,
                x: tc.draw(gs::floats::<f64>().min_value(-20.0).max_value(20.0)),
                y: tc.draw(gs::floats::<f64>().min_value(-20.0).max_value(20.0)),
                tx: a.cos(),
                ty: a.sin(),
            }
        })
        .collect()
}

/// Each reached cell holds the distance to its nearest point within reach,
/// and the position along and across the line of a point at that distance;
/// no point lies within reach of an unreached cell.
#[hegel::test(test_cases = 500)]
fn stroke_field_finds_the_nearest_point(tc: TestCase) {
    let pts = line(&tc);
    let reach = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(6.0));
    let f = stroke_field(&pts, reach).unwrap();
    let ymax = f.ymin + f.rows as f64;
    for row in 0..f.rows {
        for col in 0..f.cols {
            let offers: Vec<(f64, &LinePoint, f64, f64)> = pts
                .iter()
                .map(|p| {
                    let dx = f.xmin + col as f64 + 0.5 - p.x;
                    let dy = ymax - row as f64 - 0.5 - p.y;
                    ((dx * dx + dy * dy).sqrt(), p, dx, dy)
                })
                .filter(|o| o.0 <= reach)
                .collect();
            match f.cell(row * f.cols + col) {
                None => assert!(offers.is_empty(), "cell ({row}, {col}) missed"),
                Some((d, s, u)) => {
                    let best = offers.iter().map(|o| o.0).fold(f64::INFINITY, f64::min);
                    assert_eq!(d, best);
                    assert!(offers.iter().any(|&(dist, p, dx, dy)| {
                        dist == d && p.s == s && u == p.tx * dy - p.ty * dx
                    }));
                }
            }
        }
    }
}

/// A brush stroke's opacity is an opacity, and clear well outside it.
#[hegel::test(test_cases = 2000)]
fn brush_opacity_is_bounded(tc: TestCase) {
    let stroke = Stroke {
        alpha: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)),
        rim: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(5.0)),
        rim_width: tc.draw(gs::floats::<f64>().min_value(1e-3).max_value(50.0)),
        wobble: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(10.0)),
        granulation: tc.draw(gs::floats::<f64>().min_value(0.0).max_value(3.0)),
    };
    let unit = || tc.draw(gs::floats::<f64>().min_value(-1.0).max_value(1.0));
    let d = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1e3));
    let half = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(50.0));
    let load = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(2.0));
    let gaps = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
    let (edge, grain) = (unit(), unit());
    let a = stroke.alpha(d, half, edge, load, grain, gaps);
    assert!((0.0..=1.0).contains(&a));
    if d - half - stroke.wobble >= 1.0 {
        assert_eq!(a, 0.0);
    }
}
