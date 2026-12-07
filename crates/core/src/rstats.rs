//! R's `stats::spline()` with `method = "fmm"`: the cubic spline of
//! Forsythe, Malcolm and Moler, as `fmm_spline()` and `spline_eval()` in R's
//! `src/library/stats/src/splines.c` compute it.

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
    /// # Panics
    ///
    /// If `x` and `y` differ in length.
    pub fn fmm(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len(), "x and y must have the same length");
        let n = x.len();
        // R's code counts from 1; index 0 of these is unused.
        let at = |v: &[f64]| {
            let mut out = Vec::with_capacity(n + 1);
            out.push(0.0);
            out.extend_from_slice(v);
            out
        };
        let (xs, ys) = (at(x), at(y));
        let (mut b, mut c, mut d) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
        fmm_spline(n, &xs, &ys, &mut b, &mut c, &mut d);
        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            b: b[1..].to_vec(),
            c: c[1..].to_vec(),
            d: d[1..].to_vec(),
        }
    }

    /// Evaluate at each of `u`, in order.
    ///
    /// As R does, the interval found for one point is kept for the next
    /// while the next lies in it, so at a knot the result can depend on the
    /// points before it. Beyond the knots the end cubics are extended.
    pub fn eval(&self, u: &[f64]) -> Vec<f64> {
        let n = self.x.len();
        if n == 0 {
            return vec![f64::NAN; u.len()];
        }
        let (x, y, b, c, d) = (&self.x, &self.y, &self.b, &self.c, &self.d);
        let n_1 = n - 1;
        let mut i = 0usize;
        u.iter()
            .map(|&ul| {
                if ul < x[i] || (i < n_1 && x[i + 1] < ul) {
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
            })
            .collect()
    }
}

/// R's `fmm_spline()`, on arrays indexed from 1.
#[allow(clippy::many_single_char_names)]
fn fmm_spline(n: usize, x: &[f64], y: &[f64], b: &mut [f64], c: &mut [f64], d: &mut [f64]) {
    if n < 2 {
        return;
    }
    if n < 3 {
        let t = y[2] - y[1];
        b[1] = t / (x[2] - x[1]);
        b[2] = b[1];
        c[1] = 0.0;
        c[2] = 0.0;
        d[1] = 0.0;
        d[2] = 0.0;
        return;
    }
    let nm1 = n - 1;

    // Set up the tridiagonal system: b the diagonal, d the off-diagonal,
    // c the right-hand side.
    d[1] = x[2] - x[1];
    c[2] = (y[2] - y[1]) / d[1];
    for i in 2..n {
        d[i] = x[i + 1] - x[i];
        b[i] = 2.0 * (d[i - 1] + d[i]);
        c[i + 1] = (y[i + 1] - y[i]) / d[i];
        c[i] = c[i + 1] - c[i];
    }

    // End conditions: third derivatives at the ends from divided differences.
    b[1] = -d[1];
    b[n] = -d[nm1];
    c[1] = 0.0;
    c[n] = 0.0;
    if n > 3 {
        c[1] = c[3] / (x[4] - x[2]) - c[2] / (x[3] - x[1]);
        c[n] = c[nm1] / (x[n] - x[n - 2]) - c[n - 2] / (x[nm1] - x[n - 3]);
        c[1] = c[1] * d[1] * d[1] / (x[4] - x[1]);
        c[n] = -c[n] * d[nm1] * d[nm1] / (x[n] - x[n - 3]);
    }

    // Gaussian elimination.
    for i in 2..=n {
        let t = d[i - 1] / b[i - 1];
        b[i] -= t * d[i - 1];
        c[i] -= t * c[i - 1];
    }

    // Backward substitution.
    c[n] /= b[n];
    for i in (1..=nm1).rev() {
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i];
    }

    // Polynomial coefficients.
    b[n] = (y[n] - y[n - 1]) / d[n - 1] + d[n - 1] * (c[n - 1] + 2.0 * c[n]);
    for i in 1..=nm1 {
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i]);
        d[i] = (c[i + 1] - c[i]) / d[i];
        c[i] *= 3.0;
    }
    c[n] *= 3.0;
    d[n] = d[nm1];
}
