//! R's FMM spline.

use aquarelle_core::spline::Spline;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// R's ``spline(x, y, xout = xout, method = "fmm")$y``, for strictly
/// increasing ``x``.
#[pyfunction]
pub(crate) fn fmm_spline<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    xout: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (x, y, xout) = (x.as_slice()?, y.as_slice()?, xout.as_slice()?);
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length"));
    }
    if x.is_empty() {
        return Err(PyValueError::new_err("spline needs at least one knot"));
    }
    if !x.windows(2).all(|w| w[0] < w[1]) {
        return Err(PyValueError::new_err("x must be strictly increasing"));
    }
    let values = py
        .detach(|| Spline::fmm(x, y)?.eval(xout))
        .map_err(convert::memory_error)?;
    Ok(values.into_pyarray(py))
}
