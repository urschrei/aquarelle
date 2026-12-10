//! Bilinear resampling, as GDAL's warper does it.

use aquarelle_core::parallel;
use aquarelle_core::resample;
use aquarelle_core::resample::Grid;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use numpy::PyReadonlyArray1;
use numpy::PyReadonlyArray2;
use numpy::PyUntypedArrayMethods as _;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// GDAL's bilinear resampling of ``z`` at points ``(px, py)``, in source
/// cells from the top left, with the kernel scaled by ``scale_x`` and
/// ``scale_y`` in ``(0, 1]``. Computed on at most ``threads`` threads, by
/// default as many as the machine offers, up to 8.
#[pyfunction]
#[pyo3(signature = (z, px, py_, scale_x, scale_y, threads=None))]
pub(crate) fn bilinear_resample<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    px: PyReadonlyArray1<'py, f64>,
    py_: PyReadonlyArray1<'py, f64>,
    scale_x: f64,
    scale_y: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let grid = Grid {
        z: z.as_slice()?,
        rows: z.shape()[0],
        cols: z.shape()[1],
    };
    let (px, py_) = (px.as_slice()?, py_.as_slice()?);
    if px.len() != py_.len() {
        return Err(PyValueError::new_err("px and py must have the same length"));
    }
    if !(scale_x > 0.0 && scale_x <= 1.0 && scale_y > 0.0 && scale_y <= 1.0) {
        return Err(PyValueError::new_err("scales must be in (0, 1]"));
    }
    let threads = threads.unwrap_or_else(parallel::default_threads);
    let mut out = Vec::new();
    out.try_reserve_exact(px.len())
        .map_err(convert::memory_error)?;
    out.resize(px.len(), 0.0);
    py.detach(|| resample::bilinear(grid, px, py_, scale_x, scale_y, threads, &mut out));
    Ok(out.into_pyarray(py))
}
