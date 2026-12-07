//! Python bindings for aquarelle-core.

use aquarelle_core::hachure::{self, Field, Trace};
use aquarelle_core::resample;
use aquarelle_core::rrng::RRng;
use aquarelle_core::rstats::Spline;
use aquarelle_core::simplex::{Fbm, Simplex, grid};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

/// R's default random number generator after ``set.seed(seed)``.
#[pyclass(module = "aquarelle._core")]
struct RRandom {
    inner: RRng,
}

#[pymethods]
impl RRandom {
    #[new]
    fn new(seed: i64) -> PyResult<Self> {
        // R's set.seed() takes an integer; NA_integer_ (i32::MIN) is not a seed.
        let seed = i32::try_from(seed)
            .ok()
            .filter(|&s| s != i32::MIN)
            .ok_or_else(|| PyValueError::new_err("seed must be an R integer"))?;
        Ok(Self {
            inner: RRng::new(seed),
        })
    }

    /// ``n`` draws of ``unif_rand()``.
    fn unif_rand<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
        (0..n)
            .map(|_| self.inner.unif_rand())
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    /// ``runif(n, min, max)``.
    #[pyo3(signature = (n, min=0.0, max=1.0))]
    fn runif<'py>(
        &mut self,
        py: Python<'py>,
        n: usize,
        min: f64,
        max: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        out.extend((0..n).map(|_| self.inner.runif(min, max)));
        Ok(out.into_pyarray(py))
    }

    /// One draw of ``sample.int(n, 1)``.
    fn sample_int(&mut self, n: i64) -> PyResult<i64> {
        let n = i32::try_from(n)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| PyValueError::new_err("n must be between 1 and 2147483647"))?;
        Ok(i64::from(self.inner.sample_int(n)))
    }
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

/// ambient's ``noise_simplex(c(rows, cols), frequency, ...)`` for a seed.
///
/// ``octaves=None`` is ``fractal = "none"``; otherwise fractal Brownian motion.
/// Stricter than ambient, which accepts any number of octaves and
/// non-finite lacunarity or gain: octaves must be 1 to 256, and lacunarity
/// and gain finite.
#[pyfunction]
#[pyo3(signature = (rows, cols, seed, frequency, octaves=None, lacunarity=2.0, gain=0.5))]
#[allow(clippy::too_many_arguments)] // mirrors ambient's argument list
fn simplex_grid<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    seed: i32,
    frequency: f64,
    octaves: Option<u32>,
    lacunarity: f64,
    gain: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // R refuses dimensions above .Machine$integer.max.
    let limit = i32::MAX as usize;
    if rows > limit || cols > limit {
        return Err(PyValueError::new_err(
            "rows and cols must be at most 2147483647",
        ));
    }
    let fbm = octaves
        .map(|o| check_fbm(o, lacunarity, gain))
        .transpose()?;
    let values = py
        .detach(|| grid(rows, cols, seed, frequency, fbm.as_ref()))
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// ambient's ``gen_simplex(x, y, frequency, seed)``.
#[pyfunction]
fn simplex_points<'py>(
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

/// R's ``spline(x, y, xout = xout, method = "fmm")$y``, for strictly
/// increasing ``x``.
#[pyfunction]
fn fmm_spline<'py>(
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
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    Ok(values.into_pyarray(py))
}

/// GDAL's bilinear resampling of ``z`` at points ``(px, py)``, in source
/// cells from the top left, with the kernel scaled by ``scale_x`` and
/// ``scale_y`` in ``(0, 1]``.
#[pyfunction]
fn bilinear_resample<'py>(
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

type SegmentArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
);

/// ggwatercolor's hachure tracing: ``(x, y, xend, yend, slope, line)`` of
/// the segments traced from each seed in turn, for a slope field whose
/// first row is the top. ``line`` counts seeds from 1.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hachure_trace<'py>(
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
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    Ok((
        lines.x.into_pyarray(py),
        lines.y.into_pyarray(py),
        lines.xend.into_pyarray(py),
        lines.yend.into_pyarray(py),
        lines.slope.into_pyarray(py),
        lines.line.into_pyarray(py),
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RRandom>()?;
    m.add_function(wrap_pyfunction!(simplex_grid, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_points, m)?)?;
    m.add_function(wrap_pyfunction!(fmm_spline, m)?)?;
    m.add_function(wrap_pyfunction!(hachure_trace, m)?)?;
    m.add_function(wrap_pyfunction!(bilinear_resample, m)?)?;
    Ok(())
}
