//! Numerical core of aquarelle.
//!
//! - [`rrng`]: R's default random number generator, so that seeds give
//!   the same draws as ggwatercolor.
//! - [`mt64`]: `std::mt19937_64`, which FastNoise uses to seed itself.
//! - [`simplex`]: FastNoise's 2D simplex noise, as ambient computes it.

pub mod mt64;
pub mod rrng;
pub mod simplex;
