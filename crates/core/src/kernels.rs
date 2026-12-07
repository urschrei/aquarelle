//! Pointwise opacity of paint and washes, in the order of operations
//! ggwatercolor's R code uses, so results match R's bit for bit where both
//! use the same C library's `exp()` and `pow()`.

/// Limit `x` to `[0, 1]` as R's `pmax(pmin(x, 1), 0)` does, keeping NaN.
#[must_use]
pub fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

/// R's `x ^ y`, which squares exactly and otherwise calls `pow()`.
#[must_use]
pub fn r_pow(x: f64, y: f64) -> f64 {
    if y == 2.0 {
        return x * x;
    }
    if x == 1.0 || y == 0.0 {
        return 1.0;
    }
    x.powf(y)
}

/// Settings of a painted fill. Lengths are in cells.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub alpha: f64,
    pub pooling: f64,
    pub rim: f64,
    pub rim_width: f64,
    pub wobble: f64,
    pub granulation: f64,
}

impl Paint {
    /// Opacity of one cell, from its distances outside (`out`) and inside
    /// (`inside`) the shape and its edge, pool and grain noise.
    #[must_use]
    pub fn alpha(&self, out: f64, inside: f64, edge: f64, pool: f64, grain: f64) -> f64 {
        let signed = (out - inside) + self.wobble * edge;
        let neg = -signed;
        let depth = if neg < 0.0 { 0.0 } else { neg };
        let coverage = clamp01(0.5 - signed / 2.0);
        let body = self.alpha * (1.0 + self.pooling * pool);
        let rim = self.rim * (-depth / self.rim_width).exp();
        clamp01(coverage * (body + rim) * (1.0 + self.granulation * grain))
    }
}

/// Settings of a wash. Lengths are in cells.
#[derive(Clone, Copy, Debug)]
pub struct Wash {
    pub width: f64,
    pub alpha: f64,
    pub fade: f64,
    pub roughness: f64,
    pub granulation: f64,
}

impl Wash {
    /// Opacity of one cell at `distance` from the shape, with reach and
    /// grain noise.
    #[must_use]
    pub fn alpha(&self, distance: f64, reach: f64, grain: f64) -> f64 {
        let local = self.width * (1.0 + self.roughness * reach);
        let local = if local < f64::EPSILON {
            f64::EPSILON
        } else {
            local
        };
        let left = 1.0 - distance / local;
        let strength = r_pow(if left < 0.0 { 0.0 } else { left }, self.fade);
        clamp01(self.alpha * strength * (1.0 + self.granulation * grain))
    }
}
