//! R's default random number generator.
//!
//! Reproduces `set.seed()` followed by `unif_rand()`, `runif()` and
//! `sample.int()` under R's default `RNGkind()`: Mersenne-Twister,
//! Inversion, Rejection (R >= 3.6.0). Written from R's documented
//! behaviour (`?RNG`, `?set.seed`, `?sample`) and checked against R 4.3.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;
const TEMPERING_MASK_B: u32 = 0x9d2c_5680;
const TEMPERING_MASK_C: u32 = 0xefc6_0000;

/// 2^-32, the scale R applies to a 32-bit output.
const I2_32: f64 = 2.328_306_436_538_696_3e-10;
/// 1 / (2^32 - 1), R's `i2_32m1`, used to keep uniforms away from 0 and 1.
const I2_32M1: f64 = 2.328_306_437_080_797e-10;

/// The largest value `sample.int()` takes as `n` in integer arithmetic.
pub const INTEGER_MAX: i32 = i32::MAX;

/// R's Mersenne-Twister generator, in the state `set.seed()` leaves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RRng {
    mt: [u32; N],
    mti: usize,
}

impl RRng {
    /// The generator after `set.seed(seed)`.
    ///
    /// R stores seeds as unsigned 32-bit integers, so a negative seed acts
    /// as its two's-complement value.
    #[must_use]
    pub fn new(seed: i32) -> Self {
        Self::from_u32(seed as u32)
    }

    /// The generator after `set.seed()` with the unsigned value `seed`.
    #[must_use]
    pub fn from_u32(seed: u32) -> Self {
        let lcg = |s: u32| s.wrapping_mul(69_069).wrapping_add(1);
        // Initial scrambling.
        let mut s = seed;
        for _ in 0..50 {
            s = lcg(s);
        }
        // R fills 625 integers: the position, then the 624 words of state.
        // The position is then reset to 624, so the first is discarded.
        s = lcg(s);
        let mut mt = [0u32; N];
        for word in &mut mt {
            s = lcg(s);
            *word = s;
        }
        Self { mt, mti: N }
    }

    /// The reference generator of Matsumoto and Nishimura, seeded with
    /// `init_genrand(seed)`. Not reachable from R; used to check the core.
    #[must_use]
    pub fn init_genrand(seed: u32) -> Self {
        let mut mt = [0u32; N];
        mt[0] = seed;
        for i in 1..N {
            let prev = mt[i - 1];
            mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, mti: N }
    }

    /// The next tempered 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        if self.mti >= N {
            self.twist();
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & TEMPERING_MASK_B;
        y ^= (y << 15) & TEMPERING_MASK_C;
        y ^= y >> 18;
        y
    }

    /// R's `unif_rand()`: a uniform value in the open interval (0, 1).
    pub fn unif_rand(&mut self) -> f64 {
        let x = f64::from(self.next_u32()) * I2_32;
        if x <= 0.0 {
            0.5 * I2_32M1
        } else if 1.0 - x <= 0.0 {
            1.0 - 0.5 * I2_32M1
        } else {
            x
        }
    }

    /// R's `runif(1, min, max)`. `NaN` when the bounds are not finite or
    /// `max < min`, and `min` when they are equal.
    pub fn runif(&mut self, min: f64, max: f64) -> f64 {
        if !min.is_finite() || !max.is_finite() || max < min {
            return f64::NAN;
        }
        if min == max {
            return min;
        }
        let mut u = self.unif_rand();
        while u <= 0.0 || u >= 1.0 {
            u = self.unif_rand();
        }
        min + (max - min) * u
    }

    /// R's `R_unif_index(dn)` with rejection sampling: a whole number in
    /// `[0, dn)`, or 0 when `dn <= 0`.
    pub fn unif_index(&mut self, dn: f64) -> f64 {
        if dn <= 0.0 {
            return 0.0;
        }
        let bits = dn.log2().ceil() as u32;
        loop {
            let dv = self.rbits(bits);
            if dn > dv {
                return dv;
            }
        }
    }

    /// One draw of `sample.int(n, 1)`: a whole number in `[1, n]`.
    ///
    /// # Panics
    ///
    /// Panics if `n < 1`.
    pub fn sample_int(&mut self, n: i32) -> i32 {
        assert!(n >= 1, "n must be at least 1");
        self.unif_index(f64::from(n)) as i32 + 1
    }

    fn twist(&mut self) {
        let mag01 = |y: u32| if y & 1 == 0 { 0 } else { MATRIX_A };
        for kk in 0..N {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[(kk + 1) % N] & LOWER_MASK);
            self.mt[kk] = self.mt[(kk + M) % N] ^ (y >> 1) ^ mag01(y);
        }
        self.mti = 0;
    }

    /// `bits` random bits, drawn 16 at a time as R's `rbits()` does.
    fn rbits(&mut self, bits: u32) -> f64 {
        let mut v: i64 = 0;
        let mut n = 0;
        while n <= bits {
            let v1 = (self.unif_rand() * 65536.0).floor() as i64;
            v = v.wrapping_mul(65536).wrapping_add(v1);
            n += 16;
        }
        (v & ((1i64 << bits) - 1)) as f64
    }
}
