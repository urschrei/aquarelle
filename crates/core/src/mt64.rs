//! The 64-bit Mersenne Twister, as C++'s `std::mt19937_64`.
//!
//! FastNoise seeds its permutation table with this generator.

const NN: usize = 312;
const MM: usize = 156;
const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
const UM: u64 = 0xFFFF_FFFF_8000_0000;
const LM: u64 = 0x7FFF_FFFF;

/// `std::mt19937_64`.
#[derive(Clone, Debug)]
pub struct Mt64 {
    mt: [u64; NN],
    mti: usize,
}

impl Mt64 {
    /// The generator constructed as `std::mt19937_64 gen(seed)`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut mt = [0u64; NN];
        mt[0] = seed;
        for i in 1..NN {
            let prev = mt[i - 1];
            mt[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        Self { mt, mti: NN }
    }

    fn twist(&mut self) {
        for i in 0..NN {
            let x = (self.mt[i] & UM) | (self.mt[(i + 1) % NN] & LM);
            let mag = if x & 1 == 0 { 0 } else { MATRIX_A };
            self.mt[i] = self.mt[(i + MM) % NN] ^ (x >> 1) ^ mag;
        }
        self.mti = 0;
    }

    /// The next output, as `gen()`.
    pub fn next_u64(&mut self) -> u64 {
        if self.mti >= NN {
            self.twist();
        }
        let mut x = self.mt[self.mti];
        self.mti += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^= x >> 43;
        x
    }
}
