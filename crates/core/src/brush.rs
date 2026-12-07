//! ggwatercolor's brush strokes (`brush.R`): the cells around a line, with
//! their distance to it, and the opacity of the stroke.

use crate::kernels::clamp01;
use std::collections::TryReserveError;

/// Points along a line, evenly spaced, with unit tangents.
#[derive(Clone, Copy, Debug)]
pub struct LinePoint {
    /// Distance along the line.
    pub s: f64,
    pub x: f64,
    pub y: f64,
    pub tx: f64,
    pub ty: f64,
}

/// The cells around a line, row-major with row 0 at the top. Cells beyond
/// `reach` of every point hold NaN.
#[derive(Clone, Debug)]
pub struct StrokeField {
    pub rows: usize,
    pub cols: usize,
    /// Left and bottom edges of the grid.
    pub xmin: f64,
    pub ymin: f64,
    /// Distance to the nearest point of the line.
    pub d: Vec<f64>,
    /// That point's distance along the line.
    pub s: Vec<f64>,
    /// The offset across the line, positive to the left of travel.
    pub u: Vec<f64>,
}

impl StrokeField {
    /// Cell `k`'s `(d, s, u)`, if it is within reach of the line.
    pub fn cell(&self, k: usize) -> Option<(f64, f64, f64)> {
        (!self.d[k].is_nan()).then(|| (self.d[k], self.s[k], self.u[k]))
    }
}

/// Why a field cannot be built.
#[derive(Debug)]
pub enum FieldError {
    /// The grid would have no rows or columns, or too many cells.
    Size,
    Alloc(TryReserveError),
}

impl From<TryReserveError> for FieldError {
    fn from(e: TryReserveError) -> Self {
        Self::Alloc(e)
    }
}

/// R's `stroke_field()`: offer each cell within `pad` cells of a point of
/// the line that point's distance, offset by offset, keeping the nearest.
///
/// Offsets run over a disc of radius `pad + 1`, columns fastest, as
/// `expand.grid()` orders them. Within one offset the nearest point wins a
/// cell, ties going to the earlier point; across offsets a cell changes
/// only for a point strictly nearer, as in R.
///
/// # Errors
///
/// When the grid is empty, too large, or cannot be allocated.
pub fn stroke_field(line: &[LinePoint], reach: f64) -> Result<StrokeField, FieldError> {
    let (mut x_lo, mut x_hi, mut y_lo, mut y_hi) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in line {
        x_lo = x_lo.min(p.x);
        x_hi = x_hi.max(p.x);
        y_lo = y_lo.min(p.y);
        y_hi = y_hi.max(p.y);
    }
    let pad = reach.ceil() + 1.0;
    let xmin = x_lo.floor() - pad;
    let ymin = y_lo.floor() - pad;
    let n_col = x_hi.ceil() - xmin + pad;
    let n_row = y_hi.ceil() - ymin + pad;
    let ymax = ymin + n_row;
    let cells_f = n_row * n_col;
    if !(n_row >= 1.0 && n_col >= 1.0 && cells_f <= isize::MAX as f64 / 8.0) || !pad.is_finite() {
        return Err(FieldError::Size);
    }
    let (rows, cols) = (n_row as usize, n_col as usize);
    let mut d = Vec::new();
    d.try_reserve_exact(rows * cols)?;
    d.resize(rows * cols, f64::INFINITY);
    let mut s = Vec::new();
    s.try_reserve_exact(rows * cols)?;
    s.resize(rows * cols, f64::NAN);
    let mut u = Vec::new();
    u.try_reserve_exact(rows * cols)?;
    u.resize(rows * cols, f64::NAN);

    let base: Vec<(f64, f64)> = line
        .iter()
        .map(|p| ((p.x - xmin).floor(), (ymax - p.y).floor()))
        .collect();
    let r = pad as i64;
    let limit = (r + 1) * (r + 1);
    for orow in -r..=r {
        for ocol in -r..=r {
            if ocol * ocol + orow * orow > limit {
                continue;
            }
            for (p, &(col, row)) in line.iter().zip(&base) {
                let at_col = col + ocol as f64;
                let at_row = row + orow as f64;
                if !(at_col >= 0.0 && at_col < n_col && at_row >= 0.0 && at_row < n_row) {
                    continue;
                }
                let dx = xmin + at_col + 0.5 - p.x;
                let dy = ymax - at_row - 0.5 - p.y;
                let distance = (dx * dx + dy * dy).sqrt();
                let k = at_row as usize * cols + at_col as usize;
                // Strictly nearer, so that among equals the earliest point,
                // and the earliest offset, keeps the cell.
                if distance <= reach && distance < d[k] {
                    d[k] = distance;
                    s[k] = p.s;
                    u[k] = p.tx * dy - p.ty * dx;
                }
            }
        }
    }
    for v in &mut d {
        if v.is_infinite() {
            *v = f64::NAN;
        }
    }
    Ok(StrokeField {
        rows,
        cols,
        xmin,
        ymin,
        d,
        s,
        u,
    })
}

/// The pointwise opacity of a brush stroke (R's `brush_alpha()`).
#[derive(Clone, Copy, Debug)]
pub struct Stroke {
    pub alpha: f64,
    pub rim: f64,
    pub rim_width: f64,
    pub wobble: f64,
    pub granulation: f64,
}

impl Stroke {
    /// Opacity of a cell at `distance` from the line, where the stroke is
    /// `half_width` across each side and holds `load` of its pigment.
    /// `edge` and `grain` are noise in [-1, 1]; `gaps` the dry-brush gaps.
    pub fn alpha(
        &self,
        distance: f64,
        half_width: f64,
        edge: f64,
        load: f64,
        grain: f64,
        gaps: f64,
    ) -> f64 {
        // Negative inside the stroke.
        let signed = distance - half_width + self.wobble * edge;
        let coverage = clamp01(0.5 - signed / 2.0);
        let rim = self.rim * (-(-signed).max(0.0) / self.rim_width).exp();
        clamp01(
            coverage * (self.alpha * load + rim) * (1.0 + self.granulation * grain) * (1.0 - gaps),
        )
    }
}
