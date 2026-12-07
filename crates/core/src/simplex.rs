//! 2D simplex noise as FastNoise computes it (Jordan Peck, MIT licence),
//! in the double-precision build that the R package ambient uses.

use crate::mt64::Mt64;

const GRAD_X: [f64; 12] = [1., -1., 1., -1., 1., -1., 1., -1., 0., 0., 0., 0.];
const GRAD_Y: [f64; 12] = [1., 1., -1., -1., 0., 0., 0., 0., 1., -1., 1., -1.];

const SQRT3: f64 = 1.732_050_807_568_877_2;
const F2: f64 = 0.5 * (SQRT3 - 1.0);
const G2: f64 = (3.0 - SQRT3) / 6.0;

/// C's `(int)f` as x86-64 computes it: truncation, and `i32::MIN` when
/// the result does not fit (C leaves that case undefined).
fn trunc_int(f: f64) -> i32 {
    let t = f.trunc();
    if (-2_147_483_648.0..=2_147_483_647.0).contains(&t) {
        t as i32
    } else {
        i32::MIN
    }
}

/// FastNoise's floor: `(int)f` for `f >= 0`, else `(int)f - 1`.
///
/// For negative whole numbers this is one less than the true floor;
/// FastNoise has the same quirk, and reproducing it keeps outputs equal.
fn fast_floor(f: f64) -> i32 {
    if f >= 0.0 {
        trunc_int(f)
    } else {
        trunc_int(f).wrapping_sub(1)
    }
}

/// A seeded simplex noise generator.
#[derive(Clone, Debug)]
pub struct Simplex {
    perm: [u8; 512],
    perm12: [u8; 512],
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

impl Default for Fbm {
    fn default() -> Self {
        Self {
            octaves: 3,
            lacunarity: 2.0,
            gain: 0.5,
        }
    }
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

impl Simplex {
    /// A generator seeded as `FastNoise::SetSeed(seed)`.
    #[must_use]
    pub fn new(seed: i32) -> Self {
        // C++ converts the int seed to the 64-bit result type with sign extension.
        let mut generator = Mt64::new(i64::from(seed) as u64);
        let mut perm = [0u8; 512];
        let mut perm12 = [0u8; 512];
        for (i, p) in perm.iter_mut().take(256).enumerate() {
            *p = i as u8;
        }
        for j in 0..256 {
            let k = (generator.next_u64() % (256 - j as u64)) as usize + j;
            let l = perm[j];
            perm[j] = perm[k];
            perm[j + 256] = perm[k];
            perm[k] = l;
            perm12[j] = perm[j] % 12;
            perm12[j + 256] = perm[j] % 12;
        }
        Self { perm, perm12 }
    }

    /// The permutation table's first half: a permutation of 0..=255.
    #[must_use]
    pub fn permutation(&self) -> &[u8] {
        &self.perm[..256]
    }

    fn grad(&self, offset: u8, x: i32, y: i32, xd: f64, yd: f64) -> f64 {
        let row = self.perm[((y & 0xff) as usize) + usize::from(offset)];
        let lut = usize::from(self.perm12[((x & 0xff) as usize) + usize::from(row)]);
        xd * GRAD_X[lut] + yd * GRAD_Y[lut]
    }

    /// FastNoise's `SingleSimplex(offset, x, y)`; coordinates already scaled.
    #[must_use]
    pub fn single(&self, offset: u8, x: f64, y: f64) -> f64 {
        let mut t = (x + y) * F2;
        let i = fast_floor(x + t);
        let j = fast_floor(y + t);

        t = f64::from(i.wrapping_add(j)) * G2;
        let x0 = x - (f64::from(i) - t);
        let y0 = y - (f64::from(j) - t);

        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };

        let x1 = x0 - f64::from(i1) + G2;
        let y1 = y0 - f64::from(j1) + G2;
        let x2 = x0 - 1.0 + 2.0 * G2;
        let y2 = y0 - 1.0 + 2.0 * G2;

        let corner = |xd: f64, yd: f64, ci: i32, cj: i32| {
            let t = 0.5 - xd * xd - yd * yd;
            if t < 0.0 {
                0.0
            } else {
                let t = t * t;
                t * t * self.grad(offset, ci, cj, xd, yd)
            }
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
        let (mut x, mut y) = (x * frequency, y * frequency);
        let mut sum = self.single(self.perm[0], x, y);
        let mut amp = 1.0;
        for i in 1..fbm.octaves as usize {
            x *= fbm.lacunarity;
            y *= fbm.lacunarity;
            amp *= fbm.gain;
            sum += self.single(self.perm[i % 512], x, y) * amp;
        }
        sum * fbm.bounding()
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
) -> Result<Vec<f64>, std::collections::TryReserveError> {
    let noise = Simplex::new(seed);
    let mut out = Vec::new();
    out.try_reserve_exact(rows.saturating_mul(cols))?;
    for i in 0..rows {
        for j in 0..cols {
            let (x, y) = (j as f64, i as f64);
            out.push(match fbm {
                Some(f) => noise.get_fbm(x, y, frequency, f),
                None => noise.get(x, y, frequency),
            });
        }
    }
    Ok(out)
}
