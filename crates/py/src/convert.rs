//! Results of the core as Python objects and exceptions.

use std::collections::TryReserveError;

use numpy::Element;
use numpy::IntoPyArray as _;
use numpy::PyArray2;
use numpy::ndarray::Array2;
use pyo3::exceptions::PyMemoryError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A failed allocation as `MemoryError`.
pub(crate) fn memory_error(e: TryReserveError) -> PyErr {
    PyMemoryError::new_err(e.to_string())
}

/// `values`, row-major, as an array of `shape`.
pub(crate) fn grid<'py, T: Element>(
    py: Python<'py>,
    shape: (usize, usize),
    values: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    Array2::from_shape_vec(shape, values)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
