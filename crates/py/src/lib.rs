//! Python bindings for aquarelle-core.

use aquarelle_core::brush::{FieldError, LinePoint, Stroke, stroke_field as brush_field};
use aquarelle_core::kernels::{Paint, Wash, r_pow};
use aquarelle_core::raster::{Feature, proximity as gdal_proximity, rasterise, to_pixels};
use aquarelle_core::rrng::RRng;
use aquarelle_core::rstats::Spline;
use aquarelle_core::simplex::{Fbm, Simplex, grid};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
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
    ) -> Bound<'py, PyArray1<f64>> {
        (0..n)
            .map(|_| self.inner.runif(min, max))
            .collect::<Vec<_>>()
            .into_pyarray(py)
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

/// Rasterise polygons by cell centre, as ``terra::rasterize()`` does.
///
/// ``coords`` holds every ring's points in map coordinates (y up),
/// ``ring_offsets`` the start of each ring in ``coords`` plus the end, and
/// ``ring_feature`` the feature each ring belongs to, in ascending order.
/// Rings of one feature are filled together by the even-odd rule. Each ring
/// is turned clockwise, as GDAL turns it, then mapped to the grid whose top
/// left corner is ``(xmin, ymax)`` and whose cells are ``xres`` by ``yres``.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rasterise_rings<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    ring_offsets: PyReadonlyArray1<'py, i64>,
    ring_feature: PyReadonlyArray1<'py, i64>,
    rows: usize,
    cols: usize,
    origin: (f64, f64),
    res: (f64, f64),
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let coords = coords.as_array();
    let (offsets, owners) = (ring_offsets.as_slice()?, ring_feature.as_slice()?);
    if coords.ncols() != 2 {
        return Err(PyValueError::new_err("coords must have two columns"));
    }
    if offsets.len() != owners.len() + 1 {
        return Err(PyValueError::new_err(
            "ring_offsets must have one more entry than ring_feature",
        ));
    }
    let n = coords.nrows() as i64;
    if offsets.windows(2).any(|w| w[0] > w[1])
        || offsets.first().is_some_and(|&o| o < 0)
        || offsets.last().is_some_and(|&o| o > n)
    {
        return Err(PyValueError::new_err(
            "ring_offsets must rise within coords",
        ));
    }
    if owners.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err(
            "ring_feature must be in ascending order",
        ));
    }
    check_cells(rows, cols)?;
    let mut features: Vec<Feature> = Vec::new();
    let mut current: Option<i64> = None;
    for (k, &owner) in owners.iter().enumerate() {
        let ring: Vec<(f64, f64)> = (offsets[k]..offsets[k + 1])
            .map(|i| (coords[[i as usize, 0]], coords[[i as usize, 1]]))
            .collect();
        let ring = to_pixels(&ring, origin.0, origin.1, res.0, res.1);
        if current == Some(owner) {
            features.last_mut().expect("a feature is open").push(ring);
        } else {
            features.push(vec![ring]);
            current = Some(owner);
        }
    }
    let mask = py
        .detach(|| rasterise(&features, rows, cols))
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    let array = Array2::from_shape_vec((rows, cols), mask)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Refuse grids whose cell count does not fit in memory's address space.
fn check_cells(rows: usize, cols: usize) -> PyResult<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| PyMemoryError::new_err("grid is too large"))
}

/// Distance from each cell to the nearest ``True`` cell of ``mask``, in
/// cells, as GDAL's proximity algorithm measures it; NaN where unreached.
#[pyfunction]
fn proximity<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, bool>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (rows, cols) = mask.as_array().dim();
    check_cells(rows, cols)?;
    let cells: Vec<bool> = mask.as_array().iter().copied().collect();
    let dist = py
        .detach(|| gdal_proximity(&cells, rows, cols))
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    let values = dist
        .into_iter()
        .map(|d| d.map_or(f64::NAN, f64::from))
        .collect();
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Refuse arrays whose shapes differ from the first.
fn same_shape(arrays: &[&PyReadonlyArray2<'_, f64>]) -> PyResult<(usize, usize)> {
    let dim = arrays[0].as_array().dim();
    if arrays.iter().any(|a| a.as_array().dim() != dim) {
        return Err(PyValueError::new_err("arrays must all have the same shape"));
    }
    Ok(dim)
}

/// Opacity of a painted fill, cell by cell, from distances outside and
/// inside the shape and the edge, pool and grain noise.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn paint_kernel<'py>(
    py: Python<'py>,
    outside: PyReadonlyArray2<'py, f64>,
    inside: PyReadonlyArray2<'py, f64>,
    edge: PyReadonlyArray2<'py, f64>,
    pool: PyReadonlyArray2<'py, f64>,
    grain: PyReadonlyArray2<'py, f64>,
    alpha: f64,
    pooling: f64,
    rim: f64,
    rim_width: f64,
    wobble: f64,
    granulation: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let dim = same_shape(&[&outside, &inside, &edge, &pool, &grain])?;
    let paint = Paint {
        alpha,
        pooling,
        rim,
        rim_width,
        wobble,
        granulation,
    };
    let (o, i, e, p, g) = (
        outside.as_array(),
        inside.as_array(),
        edge.as_array(),
        pool.as_array(),
        grain.as_array(),
    );
    let values: Vec<f64> = py.detach(|| {
        o.iter()
            .zip(i.iter())
            .zip(e.iter())
            .zip(p.iter())
            .zip(g.iter())
            .map(|((((&o, &i), &e), &p), &g)| paint.alpha(o, i, e, p, g))
            .collect()
    });
    let array =
        Array2::from_shape_vec(dim, values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Opacity of a wash, cell by cell, from distances to the shape and the
/// reach and grain noise.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn wash_kernel<'py>(
    py: Python<'py>,
    distance: PyReadonlyArray2<'py, f64>,
    reach: PyReadonlyArray2<'py, f64>,
    grain: PyReadonlyArray2<'py, f64>,
    width: f64,
    alpha: f64,
    fade: f64,
    roughness: f64,
    granulation: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let dim = same_shape(&[&distance, &reach, &grain])?;
    let wash = Wash {
        width,
        alpha,
        fade,
        roughness,
        granulation,
    };
    let (d, r, g) = (distance.as_array(), reach.as_array(), grain.as_array());
    let values: Vec<f64> = py.detach(|| {
        d.iter()
            .zip(r.iter())
            .zip(g.iter())
            .map(|((&d, &r), &g)| wash.alpha(d, r, g))
            .collect()
    });
    let array =
        Array2::from_shape_vec(dim, values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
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
    let values = py.detach(|| Spline::fmm(x, y).eval(xout));
    Ok(values.into_pyarray(py))
}

/// R's ``x ^ y`` for each of ``x``, with R's special cases.
#[pyfunction]
fn rpow<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values: Vec<f64> = x.as_slice()?.iter().map(|&v| r_pow(v, y)).collect();
    Ok(values.into_pyarray(py))
}

/// The cells around a densified line (R's ``stroke_field()``).
///
/// Returns ``(d, s, u, xmin, ymin)``: arrays with row 0 at the top, NaN
/// where no point of the line is within ``reach``, and the grid's bottom
/// left corner.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn stroke_field<'py>(
    py: Python<'py>,
    line: PyReadonlyArray2<'py, f64>,
    reach: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
)> {
    let line = line.as_array();
    if line.ncols() != 5 || line.nrows() == 0 {
        return Err(PyValueError::new_err(
            "line must have rows of (s, x, y, tx, ty)",
        ));
    }
    if line.iter().any(|v| !v.is_finite()) || !reach.is_finite() || reach < 0.0 {
        return Err(PyValueError::new_err("line and reach must be finite"));
    }
    let points: Vec<LinePoint> = line
        .rows()
        .into_iter()
        .map(|r| LinePoint {
            s: r[0],
            x: r[1],
            y: r[2],
            tx: r[3],
            ty: r[4],
        })
        .collect();
    let field = py
        .detach(|| brush_field(&points, reach))
        .map_err(|e| match e {
            FieldError::Size => PyMemoryError::new_err("stroke is too large"),
            FieldError::Alloc(e) => PyMemoryError::new_err(e.to_string()),
        })?;
    let dim = (field.rows, field.cols);
    let pick = |f: fn(&(f64, f64, f64)) -> f64| -> PyResult<Array2<f64>> {
        let v: Vec<f64> = field
            .cells
            .iter()
            .map(|c| c.as_ref().map_or(f64::NAN, f))
            .collect();
        Array2::from_shape_vec(dim, v).map_err(|e| PyValueError::new_err(e.to_string()))
    };
    Ok((
        pick(|c| c.0)?.into_pyarray(py),
        pick(|c| c.1)?.into_pyarray(py),
        pick(|c| c.2)?.into_pyarray(py),
        field.xmin,
        field.ymin,
    ))
}

/// Opacity of a brush stroke, cell by cell (R's ``brush_alpha()``).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn brush_kernel<'py>(
    py: Python<'py>,
    distance: PyReadonlyArray1<'py, f64>,
    half_width: PyReadonlyArray1<'py, f64>,
    edge: PyReadonlyArray1<'py, f64>,
    load: PyReadonlyArray1<'py, f64>,
    grain: PyReadonlyArray1<'py, f64>,
    gaps: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    rim: f64,
    rim_width: f64,
    wobble: f64,
    granulation: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let arrays = [
        distance.as_slice()?,
        half_width.as_slice()?,
        edge.as_slice()?,
        load.as_slice()?,
        grain.as_slice()?,
        gaps.as_slice()?,
    ];
    let n = arrays[0].len();
    if arrays.iter().any(|a| a.len() != n) {
        return Err(PyValueError::new_err(
            "arrays must all have the same length",
        ));
    }
    let stroke = Stroke {
        alpha,
        rim,
        rim_width,
        wobble,
        granulation,
    };
    let [d, h, e, l, g, z] = arrays;
    let values: Vec<f64> = py.detach(|| {
        (0..n)
            .map(|k| stroke.alpha(d[k], h[k], e[k], l[k], g[k], z[k]))
            .collect()
    });
    Ok(values.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RRandom>()?;
    m.add_function(wrap_pyfunction!(simplex_grid, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_points, m)?)?;
    m.add_function(wrap_pyfunction!(rasterise_rings, m)?)?;
    m.add_function(wrap_pyfunction!(proximity, m)?)?;
    m.add_function(wrap_pyfunction!(paint_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(wash_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fmm_spline, m)?)?;
    m.add_function(wrap_pyfunction!(rpow, m)?)?;
    m.add_function(wrap_pyfunction!(stroke_field, m)?)?;
    m.add_function(wrap_pyfunction!(brush_kernel, m)?)?;
    Ok(())
}
