//! Simplex noise, as ambient computes it.

use aquarelle_core::parallel;
use aquarelle_core::simplex;
use aquarelle_core::simplex::Fbm;
use aquarelle_core::simplex::Simplex;
use aquarelle_core::simplex::Spec;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use numpy::PyArray2;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// ambient's ``noise_simplex(c(rows, cols), frequency, ...)`` for a seed.
///
/// ``octaves=None`` is ``fractal = "none"``; otherwise fractal Brownian motion.
/// Stricter than ambient, which accepts any number of octaves and
/// non-finite lacunarity or gain: octaves must be 1 to 256, and lacunarity
/// and gain finite.
#[pyfunction]
#[pyo3(signature = (rows, cols, seed, frequency, octaves=None, lacunarity=2.0, gain=0.5))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the arguments of ambient's noise_simplex()"
)]
pub(crate) fn simplex_grid<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    seed: i32,
    frequency: f64,
    octaves: Option<u32>,
    lacunarity: f64,
    gain: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check_dims(rows, cols)?;
    let fbm = octaves
        .map(|o| check_fbm(o, lacunarity, gain))
        .transpose()?;
    let values = py
        .detach(|| simplex::grid(rows, cols, seed, frequency, fbm.as_ref()))
        .map_err(convert::memory_error)?;
    convert::grid(py, (rows, cols), values)
}

/// One grid for ``simplex_grids``: ``(rows, cols, seed, frequency, octaves,
/// lacunarity, gain, normalise)``.
type GridSpec = (usize, usize, i32, f64, Option<u32>, f64, f64, bool);

/// Grids as ``simplex_grid`` computes each, computed together on at most
/// ``threads`` threads: by default, as many as the machine offers, up to 8.
/// With ``normalise``, a grid is divided by its largest absolute value,
/// unless that is 0. The grids do not depend on the number of threads.
#[pyfunction]
#[pyo3(signature = (specs, threads=None))]
pub(crate) fn simplex_grids<'py>(
    py: Python<'py>,
    specs: Vec<GridSpec>,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let mut checked = Vec::with_capacity(specs.len());
    for (rows, cols, seed, frequency, octaves, lacunarity, gain, normalise) in specs {
        check_dims(rows, cols)?;
        let fbm = octaves
            .map(|o| check_fbm(o, lacunarity, gain))
            .transpose()?;
        checked.push(Spec {
            rows,
            cols,
            seed,
            frequency,
            fbm,
            normalise,
        });
    }
    let threads = threads.unwrap_or_else(parallel::default_threads);
    let values = py
        .detach(|| simplex::grids(&checked, threads))
        .map_err(convert::memory_error)?;
    checked
        .iter()
        .zip(values)
        .map(|(spec, v)| convert::grid(py, (spec.rows, spec.cols), v))
        .collect()
}

/// ambient's ``gen_simplex(x, y, frequency, seed)``.
#[pyfunction]
pub(crate) fn simplex_points<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    frequency: f64,
    seed: i32,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length"));
    }
    let noise = Simplex::new(seed);
    let values: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| noise.get(a, b, frequency))
        .collect();
    Ok(values.into_pyarray(py))
}

/// Refuse dimensions above `.Machine$integer.max`, as R does.
fn check_dims(rows: usize, cols: usize) -> PyResult<()> {
    let limit = i32::MAX as usize;
    if rows > limit || cols > limit {
        return Err(PyValueError::new_err(
            "rows and cols must be at most 2147483647",
        ));
    }
    Ok(())
}

fn check_fbm(octaves: u32, lacunarity: f64, gain: f64) -> PyResult<Fbm> {
    if !(1..=256).contains(&octaves) {
        return Err(PyValueError::new_err("octaves must be between 1 and 256"));
    }
    if !lacunarity.is_finite() || !gain.is_finite() {
        return Err(PyValueError::new_err("lacunarity and gain must be finite"));
    }
    Ok(Fbm {
        octaves,
        lacunarity,
        gain,
    })
}
