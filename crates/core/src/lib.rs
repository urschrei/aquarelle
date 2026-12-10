//! Numerical core of aquarelle.
//!
//! - [`rrng`]: R's default random number generator, so that seeds give
//!   the same draws as ggwatercolor.
//! - [`mt64`]: `std::mt19937_64`, which FastNoise uses to seed itself.
//! - [`simplex`]: FastNoise's 2D simplex noise, as ambient computes it.
//! - [`spline`]: R's `spline()` (FMM).
//! - [`hachure`]: hachure lines traced down a slope field.
//! - [`resample`]: bilinear resampling as GDAL's warper does it.
//! - [`distance`]: exact Euclidean distance transforms, as SciPy's.
//! - [`composite`]: RGBA images laid over one another.
//! - [`parallel`]: work spread over threads, with results that do not
//!   depend on how many.

pub mod composite;
pub mod distance;
pub mod hachure;
pub mod mt64;
pub mod parallel;
pub mod resample;
pub mod rrng;
pub mod simplex;
pub mod spline;
