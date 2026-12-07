//! Known-answer tests: published reference outputs, and values from R 4.3.

use aquarelle_core::mt64::Mt64;
use aquarelle_core::rrng::RRng;

#[test]
fn mt19937_ten_thousandth_output() {
    // C++ [rand.predef]: the 10000th output of a default-constructed mt19937.
    let mut g = RRng::init_genrand(5489);
    let v = (0..10_000).map(|_| g.next_u32()).last().unwrap();
    assert_eq!(v, 4_123_659_995);
}

#[test]
fn mt19937_64_ten_thousandth_output() {
    // C++ [rand.predef]: the 10000th output of a default-constructed mt19937_64.
    let mut g = Mt64::new(5489);
    let v = (0..10_000).map(|_| g.next_u64()).last().unwrap();
    assert_eq!(v, 9_981_545_732_273_789_042);
}

#[test]
fn r_set_seed_42_runif() {
    // R 4.3.3: set.seed(42); print(runif(3), digits = 17), at shortest round-trip precision
    let mut g = RRng::new(42);
    let got: Vec<f64> = (0..3).map(|_| g.runif(0.0, 1.0)).collect();
    assert_eq!(
        got,
        [
            0.914_806_043_496_355_4,
            0.937_075_413_297_861_8,
            0.286_139_534_786_343_6
        ]
    );
}

#[test]
fn r_set_seed_1_sample_integer_max() {
    // R 4.3.3: set.seed(1); sample(.Machine$integer.max, 1)
    let mut g = RRng::new(1);
    assert_eq!(g.sample_int(i32::MAX), 1_140_350_788);
}
