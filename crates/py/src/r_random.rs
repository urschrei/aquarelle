//! R's random number generator.

use aquarelle_core::rrng::RRng;
use numpy::IntoPyArray as _;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;

/// R's default random number generator after ``set.seed(seed)``.
#[pyclass(module = "aquarelle._core")]
pub(crate) struct RRandom {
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
        out.try_reserve_exact(n).map_err(convert::memory_error)?;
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
