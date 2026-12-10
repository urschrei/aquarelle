//! Bilinear resampling, as GDAL's warper does it.

use aquarelle_core::resample;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use numpy::PyReadonlyArray1;
use numpy::PyReadonlyArray2;
use numpy::PyUntypedArrayMethods as _;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// GDAL's bilinear resampling of ``z`` at points ``(px, py)``, in source
/// cells from the top left, with the kernel scaled by ``scale_x`` and
/// ``scale_y`` in ``(0, 1]``.
#[pyfunction]
pub(crate) fn bilinear_resample<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    px: PyReadonlyArray1<'py, f64>,
    py_: PyReadonlyArray1<'py, f64>,
    scale_x: f64,
    scale_y: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rows, cols) = (z.shape()[0], z.shape()[1]);
    let (z, px, py_) = (z.as_slice()?, px.as_slice()?, py_.as_slice()?);
    if px.len() != py_.len() {
        return Err(PyValueError::new_err("px and py must have the same length"));
    }
    if !(scale_x > 0.0 && scale_x <= 1.0 && scale_y > 0.0 && scale_y <= 1.0) {
        return Err(PyValueError::new_err("scales must be in (0, 1]"));
    }
    let mut out = vec![0.0; px.len()];
    py.detach(|| resample::bilinear(z, rows, cols, px, py_, scale_x, scale_y, &mut out));
    Ok(out.into_pyarray(py))
}
