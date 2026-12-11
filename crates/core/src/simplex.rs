//! 2D simplex noise as FastNoise computes it (Jordan Peck, MIT licence),
//! in the double-precision build that the R package ambient uses.

use std::collections::TryReserveError;

use crate::mt64::Mt64;
use crate::parallel;

/// The name of the threads that do noise.
const THREAD_NAME: &str = "aq-noise";

/// A seeded simplex noise generator.
#[derive(Clone, Debug)]
pub struct Simplex {
    perm: [u8; 512],
    /// The gradient that FastNoise's `perm12` selects for each entry of
    /// `perm`, so that a lookup needs no second table.
    gradients: [[f64; 2]; 512],
}

impl Simplex {
    /// A generator seeded as `FastNoise::SetSeed(seed)`.
    #[must_use]
    pub fn new(seed: i32) -> Self {
        // C++ converts the int seed to the 64-bit result type with sign extension.
        let mut generator = Mt64::new(i64::from(seed) as u64);
        let mut perm = [0u8; 512];
        let mut gradients = [[0.0; 2]; 512];
        for (i, p) in perm.iter_mut().take(256).enumerate() {
            *p = i as u8;
        }
        for j in 0..256 {
            let k = (generator.next_u64() % (256 - j as u64)) as usize + j;
            let l = perm[j];
            perm[j] = perm[k];
            perm[j + 256] = perm[k];
            perm[k] = l;
            gradients[j] = GRADIENTS[usize::from(perm[j] % 12)];
            gradients[j + 256] = gradients[j];
        }
        Self { perm, gradients }
    }

    /// The permutation table's first half: a permutation of 0..=255.
    #[must_use]
    pub fn permutation(&self) -> &[u8] {
        &self.perm[..256]
    }

    /// FastNoise's `SingleSimplex(offset, x, y)`; coordinates already scaled.
    #[must_use]
    #[inline(always)]
    pub fn single(&self, offset: u8, x: f64, y: f64) -> f64 {
        let mut t = (x + y) * F2;
        let i = fast_floor(x + t);
        let j = fast_floor(y + t);

        t = f64::from(i.wrapping_add(j)) * G2;
        let x0 = x - (f64::from(i) - t);
        let y0 = y - (f64::from(j) - t);

        // (1, 0) for the lower triangle, else (0, 1), without a branch.
        let i1 = i32::from(x0 > y0);
        let j1 = 1 - i1;

        let x1 = x0 - f64::from(i1) + G2;
        let y1 = y0 - f64::from(j1) + G2;
        let x2 = x0 - 1.0 + 2.0 * G2;
        let y2 = y0 - 1.0 + 2.0 * G2;

        // The falloff is computed for every corner and then dropped where
        // `t < 0`, so that the choice is a select and not a branch.
        let corner = |xd: f64, yd: f64, ci: i32, cj: i32| {
            let t = 0.5 - xd * xd - yd * yd;
            let t2 = t * t;
            let n = t2 * t2 * self.grad(offset, ci, cj, xd, yd);
            if t < 0.0 { 0.0 } else { n }
        };
        let n0 = corner(x0, y0, i, j);
        let n1 = corner(x1, y1, i.wrapping_add(i1), j.wrapping_add(j1));
        let n2 = corner(x2, y2, i.wrapping_add(1), j.wrapping_add(1));
        70.0 * (n0 + n1 + n2)
    }

    /// `GetSimplex(x, y)` at `frequency`.
    #[must_use]
    pub fn get(&self, x: f64, y: f64, frequency: f64) -> f64 {
        self.single(0, x * frequency, y * frequency)
    }

    /// `GetSimplexFractal(x, y)` at `frequency`, with FBM.
    #[must_use]
    pub fn get_fbm(&self, x: f64, y: f64, frequency: f64, fbm: &Fbm) -> f64 {
        self.fbm_sum(x, y, frequency, fbm) * fbm.bounding()
    }

    /// The sum of the octaves, before [`Fbm::bounding`] scales it.
    #[inline]
    fn fbm_sum(&self, x: f64, y: f64, frequency: f64, fbm: &Fbm) -> f64 {
        let (mut x, mut y) = (x * frequency, y * frequency);
        let mut sum = self.single(self.perm[0], x, y);
        let mut amp = 1.0;
        for i in 1..fbm.octaves as usize {
            x *= fbm.lacunarity;
            y *= fbm.lacunarity;
            amp *= fbm.gain;
            sum += self.single(self.perm[i % 512], x, y) * amp;
        }
        sum
    }

    /// Row `i` of a grid, cell `j` sampled at `x = j`, `y = i`: as
    /// [`Simplex::get`] or [`Simplex::get_fbm`] gives each cell.
    fn fill_row(&self, row: &mut [f64], i: usize, frequency: f64, fbm: Option<&Fbm>) {
        let y = i as f64;
        match fbm {
            Some(f) => {
                let bounding = f.bounding();
                for (j, v) in row.iter_mut().enumerate() {
                    *v = self.fbm_sum(j as f64, y, frequency, f) * bounding;
                }
            }
            None => {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = self.get(j as f64, y, frequency);
                }
            }
        }
    }

    /// FastNoise's `GradCoord2D`: `(xd, yd)` dotted with the gradient of
    /// corner `(x, y)`.
    fn grad(&self, offset: u8, x: i32, y: i32, xd: f64, yd: f64) -> f64 {
        // Each index is at most 510.
        let row = self.perm[(y & 0xff) as usize + usize::from(offset)];
        let [gx, gy] = self.gradients[(x & 0xff) as usize + usize::from(row)];
        xd * gx + yd * gy
    }
}

/// Settings for fractal Brownian motion (FastNoise's `FBM` type).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fbm {
    /// Number of octaves; at least 1.
    pub octaves: u32,
    /// Frequency multiplier between octaves.
    pub lacunarity: f64,
    /// Amplitude multiplier between octaves.
    pub gain: f64,
}

impl Fbm {
    /// The factor that scales the sum of octaves back into [-1, 1].
    #[must_use]
    pub fn bounding(&self) -> f64 {
        let mut amp = self.gain;
        let mut amp_fractal = 1.0;
        for _ in 1..self.octaves {
            amp_fractal += amp;
            amp *= self.gain;
        }
        1.0 / amp_fractal
    }
}

impl Default for Fbm {
    fn default() -> Self {
        Self {
            octaves: 3,
            lacunarity: 2.0,
            gain: 0.5,
        }
    }
}

/// ambient's `noise_simplex(c(rows, cols), ...)` for a given seed, in
/// row-major order. Cell `(i, j)` is sampled at `x = j`, `y = i`.
/// `fbm = None` is `fractal = "none"`.
///
/// # Errors
///
/// Fails when `rows * cols` cells cannot be allocated.
pub fn grid(
    rows: usize,
    cols: usize,
    seed: i32,
    frequency: f64,
    fbm: Option<&Fbm>,
) -> Result<Vec<f64>, TryReserveError> {
    let spec = Spec {
        rows,
        cols,
        seed,
        frequency,
        fbm: fbm.copied(),
        normalise: false,
    };
    Ok(grids(&[spec], 1)?.pop().unwrap_or_default())
}

/// One grid of [`grids`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    /// Rows of the grid.
    pub rows: usize,
    /// Columns of the grid.
    pub cols: usize,
    /// The generator's seed.
    pub seed: i32,
    /// Frequency of the noise.
    pub frequency: f64,
    /// Fractal Brownian motion, or `None` for `fractal = "none"`.
    pub fbm: Option<Fbm>,
    /// Divide the grid by its largest absolute value, unless that is 0, as
    /// ggwatercolor's `normalise_noise()`; NaN anywhere makes it all NaN.
    pub normalise: bool,
}

/// Grids as [`grid`] computes each, in row-major order, on at most
/// `threads` threads. Rows are computed on their own, so the grids do not
/// depend on the number of threads.
///
/// # Errors
///
/// Fails when the grids cannot be allocated.
pub fn grids(specs: &[Spec], threads: usize) -> Result<Vec<Vec<f64>>, TryReserveError> {
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let mut values = Vec::new();
        values.try_reserve_exact(spec.rows.saturating_mul(spec.cols))?;
        values.resize(spec.rows * spec.cols, 0.0);
        out.push(values);
    }
    // Blocks of whole rows: each builds its own generator, which costs
    // about as much as a few hundred cells.
    let mut tasks = Vec::new();
    for (spec, values) in specs.iter().zip(&mut out) {
        if spec.cols == 0 {
            continue;
        }
        let rows = (parallel::TASK_CELLS / spec.cols).max(1);
        for (k, block) in values.chunks_mut(rows * spec.cols).enumerate() {
            tasks.push((spec, k * rows, block));
        }
    }
    let cells = specs.iter().map(|s| s.rows * s.cols).sum();
    parallel::run(
        THREAD_NAME,
        tasks,
        parallel::threads_for(cells, threads),
        |(spec, first, block)| {
            let noise = Simplex::new(spec.seed);
            for (i, row) in block.chunks_exact_mut(spec.cols).enumerate() {
                noise.fill_row(row, first + i, spec.frequency, spec.fbm.as_ref());
            }
        },
    );
    for (spec, values) in specs.iter().zip(&mut out) {
        if spec.normalise {
            normalise(values);
        }
    }
    Ok(out)
}

/// Divide by the largest absolute value, unless it is 0; NaN anywhere
/// makes every value NaN, as NumPy's `x / np.max(np.abs(x))`.
fn normalise(values: &mut [f64]) {
    let mut peak: f64 = 0.0;
    for v in values.iter() {
        let a = v.abs();
        if a.is_nan() {
            peak = f64::NAN;
            break;
        }
        if a > peak {
            peak = a;
        }
    }
    if peak != 0.0 {
        for v in values.iter_mut() {
            *v /= peak;
        }
    }
}

/// FastNoise's 12 gradients: pairs from its arrays `GRAD_X` and `GRAD_Y`.
const GRADIENTS: [[f64; 2]; 12] = [
    [1., 1.],
    [-1., 1.],
    [1., -1.],
    [-1., -1.],
    [1., 0.],
    [-1., 0.],
    [1., 0.],
    [-1., 0.],
    [0., 1.],
    [0., -1.],
    [0., 1.],
    [0., -1.],
];

const SQRT3: f64 = 1.732_050_807_568_877_2;
const F2: f64 = 0.5 * (SQRT3 - 1.0);
const G2: f64 = (3.0 - SQRT3) / 6.0;

/// C's `(int)f` as x86-64 computes it: truncation, and `i32::MIN` when
/// the result does not fit (C leaves that case undefined).
#[inline]
fn trunc_int(f: f64) -> i32 {
    // Exactly the `f` whose truncation fits, NaN excluded. Truncation
    // without the call `f.trunc()` costs, and without the clamp `as` adds.
    if f > -2_147_483_649.0 && f < 2_147_483_648.0 {
        // SAFETY: the comparisons admit only finite `f` whose truncation
        // fits.
        unsafe { f.to_int_unchecked() }
    } else {
        i32::MIN
    }
}

/// FastNoise's floor: `(int)f` for `f >= 0`, else `(int)f - 1`.
///
/// For negative whole numbers this is one less than the true floor;
/// FastNoise has the same quirk, and reproducing it keeps outputs equal.
#[inline]
fn fast_floor(f: f64) -> i32 {
    if f >= 0.0 {
        trunc_int(f)
    } else {
        trunc_int(f).wrapping_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunc_int_is_c_truncation_at_the_edges_of_i32() {
        let reference = |f: f64| {
            if f > -2_147_483_649.0 && f < 2_147_483_648.0 {
                f.trunc() as i32
            } else {
                i32::MIN
            }
        };
        let mut edges = vec![
            0.0,
            -0.0,
            f64::MIN_POSITIVE / 2.0,
            -2_147_483_648.999_9,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for end in [2_147_483_648.0, -2_147_483_648.0, -2_147_483_649.0] {
            for step in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                edges.push(end + step);
            }
        }
        for f in edges {
            assert_eq!(trunc_int(f), reference(f), "{f}");
        }
    }
}
