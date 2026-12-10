//! Euclidean distance transforms, as SciPy's.

use aquarelle_core::distance;
use aquarelle_core::distance::Mask;
use aquarelle_core::parallel;
use numpy::PyArray2;
use numpy::PyReadonlyArray2;
use numpy::PyUntypedArrayMethods as _;
use pyo3::prelude::*;

use crate::convert;

/// Each cell's Euclidean distance, in cells between centres, to the nearest
/// true cell of each mask: SciPy's ``distance_transform_edt(~mask)``, to the
/// bit, and infinite everywhere for a mask with no true cell. Computed on
/// at most ``threads`` threads, by default as many as the machine offers,
/// up to 8. Masks must be C-contiguous.
#[pyfunction]
#[pyo3(signature = (masks, threads=None))]
pub(crate) fn distance_grids<'py>(
    py: Python<'py>,
    masks: Vec<PyReadonlyArray2<'py, bool>>,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let views = masks
        .iter()
        .map(|mask| {
            Ok(Mask {
                cells: mask.as_slice()?,
                rows: mask.shape()[0],
                cols: mask.shape()[1],
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let threads = threads.unwrap_or_else(parallel::default_threads);
    let values = py
        .detach(|| distance::distances(&views, threads))
        .map_err(convert::memory_error)?;
    views
        .iter()
        .zip(values)
        .map(|(mask, v)| convert::grid(py, (mask.rows, mask.cols), v))
        .collect()
}
