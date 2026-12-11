//! Exact Euclidean distance transforms, as SciPy's `distance_transform_edt`
//! gives them.
//!
//! Meijster, Roerdink and Hesselink's algorithm, in integer arithmetic: a
//! cell's squared distance to the nearest cell of the mask is a whole
//! number, found exactly, and its square root is correctly rounded. SciPy
//! finds the nearest cell, exactly, and takes the square root of the same
//! whole number, so the two agree to the bit.
//!
//! Grids are row-major. Columns are scanned on their own, then rows on
//! their own, so the result does not depend on the number of threads.

use std::collections::TryReserveError;

use crate::parallel;

/// The name of the threads that do distance transforms.
const THREAD_NAME: &str = "aq-distance";

/// A mask: `rows * cols` cells, row-major.
#[derive(Clone, Copy, Debug)]
pub struct Mask<'a> {
    /// The cells, true in the mask.
    pub cells: &'a [bool],
    /// Rows of the grid.
    pub rows: usize,
    /// Columns of the grid.
    pub cols: usize,
}

/// Each cell's distance, in cells between centres, to the nearest cell of
/// each mask: 0 in the mask, and infinite everywhere if the mask is empty.
/// Computed on at most `threads` threads.
///
/// # Errors
///
/// Fails when the grids cannot be allocated.
///
/// # Panics
///
/// If a mask's cells are not `rows * cols` long.
pub fn distances(masks: &[Mask], threads: usize) -> Result<Vec<Vec<f64>>, TryReserveError> {
    let mut out = Vec::with_capacity(masks.len());
    for mask in masks {
        assert_eq!(mask.cells.len(), mask.rows * mask.cols);
        let mut values = Vec::new();
        values.try_reserve_exact(mask.cells.len())?;
        values.resize(mask.cells.len(), f64::INFINITY);
        out.push(values);
    }
    let cells = masks.iter().map(|m| m.cells.len()).sum();
    let threads = parallel::threads_for(cells, threads);
    let found: Vec<bool> = masks.iter().map(|m| m.cells.contains(&true)).collect();

    // Down each column: the distance, in rows, to the nearest cell of the
    // mask in that column. Each task takes a band of columns.
    let mut tasks = Vec::new();
    for ((mask, values), &found) in masks.iter().zip(&mut out).zip(&found) {
        if !found || mask.cols == 0 {
            continue;
        }
        let width = (parallel::TASK_CELLS / mask.rows.max(1)).clamp(1, mask.cols);
        let bands = mask.cols.div_ceil(width);
        let mut stripes: Vec<Vec<&mut [f64]>> = (0..bands).map(|_| Vec::new()).collect();
        for row in values.chunks_exact_mut(mask.cols) {
            let mut rest = row;
            for stripe in &mut stripes {
                let (here, after) = rest.split_at_mut(width.min(rest.len()));
                stripe.push(here);
                rest = after;
            }
        }
        for (k, stripe) in stripes.into_iter().enumerate() {
            tasks.push((*mask, k * width, stripe));
        }
    }
    parallel::run(THREAD_NAME, tasks, threads, |(mask, first, mut stripe)| {
        columns(mask, first, &mut stripe);
    });

    // Along each row: the nearest of the columns' nearest cells.
    let mut tasks = Vec::new();
    for ((mask, values), &found) in masks.iter().zip(&mut out).zip(&found) {
        if !found || mask.cols == 0 {
            continue;
        }
        let height = (parallel::TASK_CELLS / mask.cols).max(1);
        for block in values.chunks_mut(height * mask.cols) {
            tasks.push((mask.rows + mask.cols, mask.cols, block));
        }
    }
    parallel::run(THREAD_NAME, tasks, threads, |(far, cols, block)| {
        let mut scratch = Scratch::new(cols);
        for row in block.chunks_exact_mut(cols) {
            scratch.row(row, far);
        }
    });
    Ok(out)
}

/// Fill a band of columns, starting at column `first`, with each cell's
/// distance in rows to the nearest cell of the mask in its column, or at
/// least `rows + cols` where its column has none.
fn columns(mask: Mask, first: usize, stripe: &mut [&mut [f64]]) {
    let far = (mask.rows + mask.cols) as f64;
    // Down: the distance to the nearest cell of the mask above or here.
    for r in 0..stripe.len() {
        let (done, rest) = stripe.split_at_mut(r);
        let here = &mut *rest[0];
        let cells = &mask.cells[r * mask.cols + first..][..here.len()];
        match done.last() {
            None => {
                for (v, &m) in here.iter_mut().zip(cells) {
                    *v = if m { 0.0 } else { far };
                }
            }
            Some(above) => {
                for ((v, &m), &a) in here.iter_mut().zip(cells).zip(above.iter()) {
                    *v = if m { 0.0 } else { a + 1.0 };
                }
            }
        }
    }
    // Up: the distance to the nearest cell below, where that is nearer.
    // The values are whole numbers: where `below < v <= below + 1`, `v`
    // is already `below + 1`, so the test `below + 1 < v` gives the same
    // values as `below < v`. The select compiles to MINSD, as `f64::min`
    // does not.
    for r in (1..stripe.len()).rev() {
        let (upper, lower) = stripe.split_at_mut(r);
        let (here, below) = (&mut *upper[r - 1], &*lower[0]);
        for (v, &b) in here.iter_mut().zip(below.iter()) {
            let up = b + 1.0;
            *v = if up < *v { up } else { *v };
        }
    }
}

/// The stacks of one row's lower envelope.
struct Scratch {
    /// The squared distance down each column.
    h: Vec<i64>,
    /// For each part of the envelope, the column nearest to it.
    s: Vec<usize>,
    /// For each part of the envelope, its first column.
    t: Vec<usize>,
    /// For each part of the envelope, the squared distance at its first
    /// column.
    start: Vec<i64>,
}

impl Scratch {
    fn new(cols: usize) -> Self {
        Self {
            h: vec![0; cols],
            s: vec![0; cols],
            t: vec![0; cols],
            start: vec![0; cols],
        }
    }

    /// Replace a row of distances down the columns by the distance to the
    /// nearest cell of the mask. Every row has a column with a cell of the
    /// mask, which is nearer than any column of distance `far` or more.
    fn row(&mut self, row: &mut [f64], far: usize) {
        let n = row.len();
        let h = &mut self.h[..n];
        // Whole numbers below rows + cols, far beyond 2^53.
        for (h, &v) in h.iter_mut().zip(row.iter()) {
            let g = v as i64;
            *h = g * g;
        }
        let h = &*h;
        let s = &mut self.s[..n];
        let t = &mut self.t[..n];
        let start = &mut self.start[..n];
        // Squared distance from column x to the nearest cell in column i.
        let f = |x: usize, i: usize| {
            let d = x as i64 - i as i64;
            d * d + h[i]
        };
        // The first column from which u is nearer than i < u.
        let sep = |i: usize, u: usize| {
            let (a, b) = (i as i64, u as i64);
            (b * b - a * a + h[u] - h[i]).div_euclid(2 * (b - a)) + 1
        };
        debug_assert!(h.iter().any(|&v| v < (far * far) as i64));

        let mut q = 0usize;
        s[0] = 0;
        t[0] = 0;
        start[0] = h[0];
        for u in 1..n {
            loop {
                let here = f(t[q], u);
                if start[q] <= here {
                    let w = sep(s[q], u);
                    if w < n as i64 {
                        q += 1;
                        s[q] = u;
                        t[q] = w as usize;
                        start[q] = f(t[q], u);
                    }
                    break;
                }
                if q == 0 {
                    s[0] = u;
                    start[0] = here;
                    break;
                }
                q -= 1;
            }
        }

        // Each part of the envelope, from its first column to the next
        // part's: `t` increases strictly, as `sep` finds where u is nearer.
        let mut end = n;
        for k in (0..=q).rev() {
            let (first, nearest) = (t[k], s[k]);
            for (u, v) in (first..end).zip(&mut row[first..end]) {
                *v = (f(u, nearest) as f64).sqrt();
            }
            end = first;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each cell's distance to the nearest cell of the mask, by brute force.
    fn brute(cells: &[bool], rows: usize, cols: usize) -> Vec<f64> {
        let mut out = vec![f64::INFINITY; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                for i in 0..rows {
                    for j in 0..cols {
                        if cells[i * cols + j] {
                            let d = (r.abs_diff(i).pow(2) + c.abs_diff(j).pow(2)) as f64;
                            out[r * cols + c] = out[r * cols + c].min(d.sqrt());
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn matches_brute_force() {
        // A small linear congruential generator: masks of every density.
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as u32
        };
        for _ in 0..300 {
            let rows = 1 + next() as usize % 13;
            let cols = 1 + next() as usize % 13;
            let density = next() % 100;
            let cells: Vec<bool> = (0..rows * cols).map(|_| next() % 100 < density).collect();
            let mask = Mask {
                cells: &cells,
                rows,
                cols,
            };
            let want = brute(&cells, rows, cols);
            for threads in [1, 3] {
                let got = distances(&[mask], threads).unwrap().pop().unwrap();
                assert_eq!(got, want, "{rows} x {cols} at {density}%");
            }
        }
    }

    #[test]
    fn empty_masks_are_infinitely_far() {
        let cells = vec![false; 6];
        let mask = Mask {
            cells: &cells,
            rows: 2,
            cols: 3,
        };
        let got = distances(
            &[
                mask,
                Mask {
                    cells: &[],
                    rows: 0,
                    cols: 4,
                },
            ],
            2,
        )
        .unwrap();
        assert!(got[0].iter().all(|v| v.is_infinite()));
        assert!(got[1].is_empty());
    }

    #[test]
    fn threads_do_not_change_large_grids() {
        let (rows, cols) = (300, 200);
        let cells: Vec<bool> = (0..rows * cols)
            .map(|k| k % 977 == 0 || k % 1301 == 5)
            .collect();
        let mask = Mask {
            cells: &cells,
            rows,
            cols,
        };
        let one = distances(&[mask, mask], 1).unwrap();
        let many = distances(&[mask, mask], 5).unwrap();
        assert_eq!(one, many);
    }
}
