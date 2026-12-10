//! RGBA images laid over one another.

use aquarelle_core::composite;
use aquarelle_core::composite::Image;
use aquarelle_core::parallel;
use numpy::IntoPyArray as _;
use numpy::PyArray3;
use numpy::PyReadonlyArray3;
use numpy::PyUntypedArrayMethods as _;
use numpy::ndarray::Array3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// Straight RGBA images, each ``(rgba, row, col)`` with ``rgba`` of shape
/// ``(rows, cols, 4)``, laid "over" one another in order on a transparent
/// grid of ``rows`` by ``cols`` cells, each at its row and column, and
/// rounded to bytes once. A clear cell has the colour of the image covering
/// it whose centre is nearest, measured in that image's height and width,
/// and a cell no image covers is transparent black. Computed on at most
/// ``threads`` threads, by default as many as the machine offers, up to 8.
/// Images must be C-contiguous.
#[pyfunction]
#[pyo3(signature = (images, rows, cols, threads=None))]
pub(crate) fn composite_images<'py>(
    py: Python<'py>,
    images: Vec<(PyReadonlyArray3<'py, u8>, usize, usize)>,
    rows: usize,
    cols: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let mut placed = Vec::with_capacity(images.len());
    for (rgba, row, col) in &images {
        let shape = rgba.shape();
        if shape[2] != 4 {
            return Err(PyValueError::new_err("images must have 4 channels"));
        }
        // Positions near usize::MAX must not wrap round into the grid.
        let fits = |start: usize, len: usize, limit: usize| {
            start.checked_add(len).is_some_and(|end| end <= limit)
        };
        if !(fits(*row, shape[0], rows) && fits(*col, shape[1], cols)) {
            return Err(PyValueError::new_err("images must lie within the grid"));
        }
        placed.push(Image {
            rgba: rgba.as_slice()?,
            rows: shape[0],
            cols: shape[1],
            row: *row,
            col: *col,
        });
    }
    let threads = threads.unwrap_or_else(parallel::default_threads);
    let values = py
        .detach(|| composite::over(&placed, rows, cols, threads))
        .map_err(convert::memory_error)?;
    Array3::from_shape_vec((rows, cols, 4), values)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
