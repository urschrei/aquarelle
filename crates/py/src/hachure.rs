//! Hachure lines traced down a slope field.

use aquarelle_core::hachure;
use aquarelle_core::hachure::Field;
use aquarelle_core::hachure::Trace;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use numpy::PyReadonlyArray1;
use numpy::PyReadonlyArray2;
use numpy::PyUntypedArrayMethods as _;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// ggwatercolor's hachure tracing: ``(x, y, xend, yend, slope, line)`` of
/// the segments traced from each seed in turn, for a slope field whose
/// first row is the top. ``line`` counts seeds from 1.
#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the arguments of ggwatercolor's hachure_lines()"
)]
pub(crate) fn hachure_trace<'py>(
    py: Python<'py>,
    slope: PyReadonlyArray2<'py, f64>,
    dx: PyReadonlyArray2<'py, f64>,
    dy: PyReadonlyArray2<'py, f64>,
    seeds_x: PyReadonlyArray1<'py, f64>,
    seeds_y: PyReadonlyArray1<'py, f64>,
    separation: f64,
    step: f64,
    max_steps: usize,
    min_steps: usize,
) -> PyResult<SegmentArrays<'py>> {
    let shape = slope.shape();
    if dx.shape() != shape || dy.shape() != shape {
        return Err(PyValueError::new_err(
            "slope, dx and dy must have the same shape",
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let (sx, sy) = (seeds_x.as_slice()?, seeds_y.as_slice()?);
    if sx.len() != sy.len() {
        return Err(PyValueError::new_err(
            "seeds_x and seeds_y must have the same length",
        ));
    }
    let on_grid = |x: f64, y: f64| x >= 0.0 && x < cols as f64 && y >= 0.0 && y < rows as f64;
    if !sx.iter().zip(sy).all(|(&x, &y)| on_grid(x, y)) {
        return Err(PyValueError::new_err("seeds must lie on the grid"));
    }
    if !(separation.is_finite() && separation > 0.0 && step.is_finite() && step > 0.0) {
        return Err(PyValueError::new_err(
            "separation and step must be positive and finite",
        ));
    }
    let field = Field {
        slope: slope.as_slice()?,
        dx: dx.as_slice()?,
        dy: dy.as_slice()?,
        rows,
        cols,
    };
    let trace = Trace {
        separation,
        step,
        max_steps,
        min_steps,
    };
    let lines = py
        .detach(|| hachure::hachure_lines(&field, sx, sy, trace))
        .map_err(convert::memory_error)?;
    Ok((
        lines.x.into_pyarray(py),
        lines.y.into_pyarray(py),
        lines.xend.into_pyarray(py),
        lines.yend.into_pyarray(py),
        lines.slope.into_pyarray(py),
        lines.line.into_pyarray(py),
    ))
}

/// ``(x, y, xend, yend, slope, line)``.
type SegmentArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
);
