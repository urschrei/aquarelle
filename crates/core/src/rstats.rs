//! R's `stats::spline()` with `method = "fmm"`: the cubic spline of
//! Forsythe, Malcolm and Moler (*Computer Methods for Mathematical
//! Computations*, Prentice-Hall, 1977), from their routines SPLINE and SEVAL.
//!
//! Two details follow R's outputs rather than the book's Fortran: the end
//! conditions multiply left to right (`c * d * d`, not `c * d**2`), and an
//! evaluation keeps the last interval in the cases described at
//! [`Spline::eval`].

use std::collections::TryReserveError;

/// A cubic spline through knots `x` (strictly increasing) and values `y`.
///
/// Between `x[i]` and `x[i + 1]` the spline is
/// `y[i] + dx * (b[i] + dx * (c[i] + dx * d[i]))` with `dx = u - x[i]`.
#[derive(Clone, Debug)]
pub struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl Spline {
    /// Fit the spline, with FMM's end conditions: the third derivative at
    /// each end matches that of a cubic through the four nearest knots.
    ///
    /// # Errors
    ///
    /// If the coefficients cannot be allocated.
    ///
    /// # Panics
    ///
    /// If `x` and `y` differ in length.
    #[allow(clippy::many_single_char_names)]
    pub fn fmm(x: &[f64], y: &[f64]) -> Result<Self, TryReserveError> {
        assert_eq!(x.len(), y.len(), "x and y must have the same length");
        let n = x.len();
        let (mut b, mut c, mut d) = (filled(n, 0.0)?, filled(n, 0.0)?, filled(n, 0.0)?);
        if n == 2 {
            b[0] = (y[1] - y[0]) / (x[1] - x[0]);
            b[1] = b[0];
        } else if n > 2 {
            fmm_coefficients(x, y, &mut b, &mut c, &mut d);
        }
        Ok(Self {
            x: copied(x)?,
            y: copied(y)?,
            b,
            c,
            d,
        })
    }

    /// Evaluate at each of `u`, in order.
    ///
    /// As in SEVAL, the interval found for one point is kept for the next
    /// while the next lies in it, ends included, so at a knot the result can
    /// depend on the points before it. As in R, the search starts afresh for
    /// each call, and the last interval is kept for any point beyond it.
    /// Beyond the knots the end cubics are extended.
    ///
    /// # Errors
    ///
    /// If the result cannot be allocated.
    pub fn eval(&self, u: &[f64]) -> Result<Vec<f64>, TryReserveError> {
        let n = self.x.len();
        if n == 0 {
            return filled(u.len(), f64::NAN);
        }
        let (x, y, b, c, d) = (&self.x, &self.y, &self.b, &self.c, &self.d);
        let last = n - 1;
        let mut i = 0usize;
        let mut out = Vec::new();
        out.try_reserve_exact(u.len())?;
        out.extend(u.iter().map(|&ul| {
            if ul < x[i] || (i < last && x[i + 1] < ul) {
                // Bisect for the last knot at or below ul.
                i = 0;
                let mut j = n;
                loop {
                    let k = (i + j) / 2;
                    if ul < x[k] {
                        j = k;
                    } else {
                        i = k;
                    }
                    if j <= i + 1 {
                        break;
                    }
                }
            }
            let dx = ul - x[i];
            y[i] + dx * (b[i] + dx * (c[i] + dx * d[i]))
        }));
        Ok(out)
    }
}

fn filled(n: usize, value: f64) -> Result<Vec<f64>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)?;
    v.resize(n, value);
    Ok(v)
}

fn copied(values: &[f64]) -> Result<Vec<f64>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len())?;
    v.extend_from_slice(values);
    Ok(v)
}

/// SPLINE's coefficients, for three or more knots.
#[allow(clippy::many_single_char_names)]
fn fmm_coefficients(x: &[f64], y: &[f64], b: &mut [f64], c: &mut [f64], d: &mut [f64]) {
    let n = x.len();
    let last = n - 1;

    // The tridiagonal system: b the diagonal, d the off-diagonal, c the
    // right-hand side (divided differences).
    d[0] = x[1] - x[0];
    c[1] = (y[1] - y[0]) / d[0];
    for i in 1..last {
        d[i] = x[i + 1] - x[i];
        b[i] = 2.0 * (d[i - 1] + d[i]);
        c[i + 1] = (y[i + 1] - y[i]) / d[i];
        c[i] = c[i + 1] - c[i];
    }

    // End conditions: the third derivative at each end is that of the cubic
    // through the four nearest knots. With three knots it is 0.
    b[0] = -d[0];
    b[last] = -d[last - 1];
    c[0] = 0.0;
    c[last] = 0.0;
    if n > 3 {
        c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0]);
        c[last] = c[last - 1] / (x[last] - x[last - 2]) - c[last - 2] / (x[last - 1] - x[last - 3]);
        c[0] = c[0] * d[0] * d[0] / (x[3] - x[0]);
        c[last] = -c[last] * d[last - 1] * d[last - 1] / (x[last] - x[last - 3]);
    }

    // Forward elimination, then back substitution.
    for i in 1..n {
        let t = d[i - 1] / b[i - 1];
        b[i] -= t * d[i - 1];
        c[i] -= t * c[i - 1];
    }
    c[last] /= b[last];
    for i in (0..last).rev() {
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i];
    }

    // The cubics' coefficients.
    b[last] = (y[last] - y[last - 1]) / d[last - 1] + d[last - 1] * (c[last - 1] + 2.0 * c[last]);
    for i in 0..last {
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i]);
        d[i] = (c[i + 1] - c[i]) / d[i];
        c[i] *= 3.0;
    }
    c[last] *= 3.0;
    d[last] = d[last - 1];
}
