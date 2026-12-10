//! Python bindings for aquarelle-core: one module for each module of the
//! core that Python uses.

mod composite;
mod convert;
mod distance;
mod hachure;
mod r_random;
mod resample;
mod simplex;
mod spline;

use pyo3::prelude::*;

use crate::r_random::RRandom;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RRandom>()?;
    m.add_function(wrap_pyfunction!(simplex::simplex_grid, m)?)?;
    m.add_function(wrap_pyfunction!(simplex::simplex_grids, m)?)?;
    m.add_function(wrap_pyfunction!(distance::distance_grids, m)?)?;
    m.add_function(wrap_pyfunction!(composite::composite_images, m)?)?;
    m.add_function(wrap_pyfunction!(simplex::simplex_points, m)?)?;
    m.add_function(wrap_pyfunction!(spline::fmm_spline, m)?)?;
    m.add_function(wrap_pyfunction!(hachure::hachure_trace, m)?)?;
    m.add_function(wrap_pyfunction!(resample::bilinear_resample, m)?)?;
    Ok(())
}
