//! Hachure lines traced down a slope field, as ggwatercolor's
//! `hachure_lines()` and `trace_line()`.
//!
//! Positions are in cells from the bottom left of the grid, with `x` to the
//! right and `y` up. Grids are row-major with row 0 at the top.

use std::collections::TryReserveError;
use std::iter;

/// Trace a line from each seed in turn, skipping seeds in taken blocks and
/// dropping lines of fewer than `min_steps` steps.
///
/// Seeds must lie on the grid: `0 <= x < cols` and `0 <= y < rows`.
pub fn hachure_lines(
    field: &Field,
    seeds_x: &[f64],
    seeds_y: &[f64],
    trace: Trace,
) -> Result<Segments, TryReserveError> {
    let mut taken = Taken::new(field, trace.separation)?;
    let mut out = Segments::default();
    let mut line = Line::default();
    for (s, (&x, &y)) in seeds_x.iter().zip(seeds_y).enumerate() {
        if taken.get(x, y) {
            continue;
        }
        line.follow(field, x, y, &taken, trace)?;
        let n = line.slopes.len();
        if n < trace.min_steps {
            continue;
        }
        for (&px, &py) in line.xs.iter().zip(&line.ys) {
            taken.set(px, py);
        }
        for v in [
            &mut out.x,
            &mut out.y,
            &mut out.xend,
            &mut out.yend,
            &mut out.slope,
        ] {
            v.try_reserve(n)?;
        }
        out.line.try_reserve(n)?;
        out.x.extend_from_slice(&line.xs[..n]);
        out.y.extend_from_slice(&line.ys[..n]);
        out.xend.extend_from_slice(&line.xs[1..]);
        out.yend.extend_from_slice(&line.ys[1..]);
        out.slope.extend_from_slice(&line.slopes);
        out.line.extend(iter::repeat_n(s as u64 + 1, n));
    }
    Ok(out)
}

/// The slope and downhill direction of each cell; `slope` is NaN off the
/// surface, on level ground and on ground too flat for lines.
pub struct Field<'a> {
    pub slope: &'a [f64],
    pub dx: &'a [f64],
    pub dy: &'a [f64],
    pub rows: usize,
    pub cols: usize,
}

impl Field<'_> {
    /// The cell under `(x, y)`, which must lie on the grid.
    fn cell(&self, x: f64, y: f64) -> usize {
        // R: (n_row - floor(y)) + floor(x) * n_row, 1-based and by column.
        let row = self.rows - 1 - y.floor() as usize;
        row * self.cols + x.floor() as usize
    }
}

/// Line segments: `line` is the 1-based index of the seed each starts from.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Segments {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub xend: Vec<f64>,
    pub yend: Vec<f64>,
    pub slope: Vec<f64>,
    pub line: Vec<u64>,
}

/// Settings of [`hachure_lines`]; lengths are in cells.
#[derive(Debug, Clone, Copy)]
pub struct Trace {
    pub separation: f64,
    pub step: f64,
    pub max_steps: usize,
    pub min_steps: usize,
}

/// Blocks of `separation` cells that a line occupies.
struct Taken {
    blocks: Vec<bool>,
    rows: usize,
    cols: usize,
    separation: f64,
}

impl Taken {
    fn new(field: &Field, separation: f64) -> Result<Self, TryReserveError> {
        let rows = (field.rows as f64 / separation).ceil() as usize;
        let cols = (field.cols as f64 / separation).ceil() as usize;
        // Too many blocks to count is too many to allocate.
        let n = rows.saturating_mul(cols);
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(n)?;
        blocks.resize(n, false);
        Ok(Self {
            blocks,
            rows,
            cols,
            separation,
        })
    }

    /// R's `block_index()`, 0-based and by row.
    fn index(&self, x: f64, y: f64) -> usize {
        let rows = self.rows as f64;
        let row = (rows - (y / self.separation).floor()).min(rows).max(1.0);
        let col = ((x / self.separation).floor() + 1.0).min(self.cols as f64);
        (row as usize - 1) * self.cols + (col as usize - 1)
    }

    fn get(&self, x: f64, y: f64) -> bool {
        self.blocks[self.index(x, y)]
    }

    fn set(&mut self, x: f64, y: f64) {
        let i = self.index(x, y);
        self.blocks[i] = true;
    }
}

/// One traced line. Its buffers are kept from one seed to the next.
#[derive(Default)]
struct Line {
    /// Positions, one more than `slopes`.
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// The slope at the start of each step.
    slopes: Vec<f64>,
}

impl Line {
    /// Follow the slope down from `(x, y)` until the line leaves the
    /// surface or the grid, enters a taken block, or has `max_steps` steps.
    fn follow(
        &mut self,
        field: &Field,
        mut x: f64,
        mut y: f64,
        taken: &Taken,
        trace: Trace,
    ) -> Result<(), TryReserveError> {
        self.xs.clear();
        self.ys.clear();
        self.slopes.clear();
        self.xs.try_reserve(1)?;
        self.ys.try_reserve(1)?;
        self.xs.push(x);
        self.ys.push(y);
        let (cols, rows) = (field.cols as f64, field.rows as f64);
        for _ in 0..trace.max_steps {
            let cell = field.cell(x, y);
            let slope = field.slope[cell];
            if slope.is_nan() {
                break;
            }
            x += field.dx[cell] * trace.step;
            y += field.dy[cell] * trace.step;
            // R stops with an error on a NaN position; here the line ends.
            if !(x >= 0.0 && x < cols && y >= 0.0 && y < rows) {
                break;
            }
            if taken.get(x, y) {
                break;
            }
            self.xs.try_reserve(1)?;
            self.ys.try_reserve(1)?;
            self.slopes.try_reserve(1)?;
            self.xs.push(x);
            self.ys.push(y);
            self.slopes.push(slope);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ramp_gives_lines_down_its_slope() {
        // Heights fall to the right: lines run in +x.
        let (rows, cols) = (6, 10);
        let slope = vec![10.0; rows * cols];
        let dx = vec![1.0; rows * cols];
        let dy = vec![0.0; rows * cols];
        let field = Field {
            slope: &slope,
            dx: &dx,
            dy: &dy,
            rows,
            cols,
        };
        let trace = Trace {
            separation: 2.0,
            step: 0.5,
            max_steps: 2000,
            min_steps: 1,
        };
        let lines = hachure_lines(&field, &[0.25, 0.3], &[1.5, 1.6], trace).unwrap();
        // The second seed lies in a block the first line took.
        assert!(lines.line.iter().all(|&l| l == 1));
        assert_eq!(lines.x.len(), 19);
        assert_eq!(*lines.xend.last().unwrap(), 9.75);
    }
}
