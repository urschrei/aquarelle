//! Numerical core of aquarelle.
//!
//! - [`rrng`]: R's default random number generator, so that seeds give
//!   the same draws as ggwatercolor.
//! - [`kernels`]: pointwise opacity of paint and washes.
//! - [`mt64`]: `std::mt19937_64`, which FastNoise uses to seed itself.
//! - [`simplex`]: FastNoise's 2D simplex noise, as ambient computes it.
//! - [`raster`]: polygon rasterisation by cell centre and proximity, as GDAL
//!   and terra compute them.

pub mod kernels;
pub mod mt64;
pub mod raster;
pub mod rrng;
pub mod simplex;
