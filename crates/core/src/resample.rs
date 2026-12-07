//! Bilinear resampling with a kernel that widens for coarser targets, as
//! GDAL's warper does.
//!
//! Positions are in source cells from the top left of the grid, `x` to the
//! right and `y` down, so that the centre of cell `(r, c)` is at
//! `(c + 0.5, r + 0.5)`. Grids are row-major.

/// Resample `z` (`rows` by `cols`, NaN where unknown) at points `(px, py)`.
///
/// The tent kernel is scaled by `scale_x` and `scale_y`, each in `(0, 1]`:
/// a target cell `1 / scale` source cells wide averages the cells under it.
/// Unknown cells and cells beyond the edge drop out of the weights. A point
/// whose own cell is unknown or off the grid is unknown.
///
/// # Panics
///
/// If `px`, `py` and `out` differ in length, `z` is not `rows * cols`
/// long, or a scale is not in `(0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn bilinear(
    z: &[f64],
    rows: usize,
    cols: usize,
    px: &[f64],
    py: &[f64],
    scale_x: f64,
    scale_y: f64,
    out: &mut [f64],
) {
    assert_eq!(z.len(), rows * cols);
    assert!(px.len() == py.len() && px.len() == out.len());
    assert!(scale_x > 0.0 && scale_x <= 1.0 && scale_y > 0.0 && scale_y <= 1.0);
    // Taps past the grid have no weight, so no radius need exceed it.
    let radius_x = (1.0 / scale_x).ceil().min(cols as f64 + 1.0) as i64;
    let radius_y = (1.0 / scale_y).ceil().min(rows as f64 + 1.0) as i64;
    let kernel = Kernel {
        z,
        rows: rows as i64,
        cols: cols as i64,
        scale_x,
        scale_y,
        radius_x,
        radius_y,
    };
    // Points are independent: share them among threads when there are
    // enough taps to pay for them.
    let taps = (4 * radius_x * radius_y) as f64 * px.len() as f64;
    let threads = if taps < 1e6 {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    let chunk = px.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for ((px, py), out) in px
            .chunks(chunk)
            .zip(py.chunks(chunk))
            .zip(out.chunks_mut(chunk))
        {
            let kernel = &kernel;
            scope.spawn(move || kernel.sample(px, py, out));
        }
    });
}

struct Kernel<'a> {
    z: &'a [f64],
    rows: i64,
    cols: i64,
    scale_x: f64,
    scale_y: f64,
    radius_x: i64,
    radius_y: i64,
}

impl Kernel<'_> {
    fn sample(&self, px: &[f64], py: &[f64], out: &mut [f64]) {
        let Kernel {
            z,
            rows,
            cols,
            scale_x,
            scale_y,
            radius_x,
            radius_y,
        } = *self;
        let mut wx = Vec::new();
        for ((&x, &y), o) in px.iter().zip(py).zip(out.iter_mut()) {
            *o = f64::NAN;
            let (cx, cy) = (x.floor(), y.floor());
            // NaN fails both comparisons.
            if !(cx >= 0.0 && cx < cols as f64 && cy >= 0.0 && cy < rows as f64) {
                continue;
            }
            if z[cy as usize * cols as usize + cx as usize].is_nan() {
                continue;
            }
            // Rows and columns of the kernel's taps, from -radius + 1 to
            // radius about the centre just above and left of the point.
            let (ix, iy) = ((x - 0.5).floor(), (y - 0.5).floor());
            let (dx, dy) = (x - 0.5 - ix, y - 0.5 - iy);
            let (ix, iy) = (ix as i64, iy as i64);
            let i0 = (1 - radius_x).max(-ix);
            let i1 = radius_x.min(cols - 1 - ix);
            let j0 = (1 - radius_y).max(-iy);
            let j1 = radius_y.min(rows - 1 - iy);
            wx.clear();
            wx.extend((i0..=i1).map(|i| (1.0 - (i as f64 - dx).abs() * scale_x).max(0.0)));
            let (mut total, mut weight) = (0.0, 0.0);
            for j in j0..=j1 {
                let wy = (1.0 - (j as f64 - dy).abs() * scale_y).max(0.0);
                let row = &z[((iy + j) * cols) as usize..][..cols as usize];
                for (i, &w) in (i0..=i1).zip(&wx) {
                    let h = row[(ix + i) as usize];
                    if !h.is_nan() {
                        let w = w * wy;
                        total += w * h;
                        weight += w;
                    }
                }
            }
            if weight > 1e-10 {
                *o = total / weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coarse_cell_averages_the_cells_under_it() {
        // Two by two cells, sampled at the centre with a kernel two cells
        // wide: every cell weighs the same.
        let z = [1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0];
        bilinear(&z, 2, 2, &[1.0], &[1.0], 0.5, 0.5, &mut out);
        assert_eq!(out[0], 2.5);
        // An unknown cell drops out; the point's own cell must be known.
        let z = [1.0, f64::NAN, 3.0, 4.0];
        bilinear(&z, 2, 2, &[0.5], &[0.5], 1.0, 1.0, &mut out);
        assert_eq!(out[0], 1.0);
        bilinear(&z, 2, 2, &[1.5], &[0.5], 1.0, 1.0, &mut out);
        assert!(out[0].is_nan());
    }

    #[test]
    fn threads_give_what_one_pass_gives() {
        // Enough points and taps to share among threads.
        let (rows, cols) = (300, 400);
        let z: Vec<f64> = (0..rows * cols)
            .map(|k| {
                if k % 97 == 0 {
                    f64::NAN
                } else {
                    (k as f64 * 0.37).sin() * 100.0
                }
            })
            .collect();
        let n = 50_000;
        let px: Vec<f64> = (0..n).map(|k| (k as f64 * 0.61803) % 402.0 - 1.0).collect();
        let py: Vec<f64> = (0..n).map(|k| (k as f64 * 0.41421) % 302.0 - 1.0).collect();
        let (sx, sy) = (0.3, 0.45);
        let mut threaded = vec![0.0; n];
        bilinear(&z, rows, cols, &px, &py, sx, sy, &mut threaded);
        let kernel = Kernel {
            z: &z,
            rows: rows as i64,
            cols: cols as i64,
            scale_x: sx,
            scale_y: sy,
            radius_x: 4,
            radius_y: 3,
        };
        let mut single = vec![0.0; n];
        kernel.sample(&px, &py, &mut single);
        let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
        assert!(threaded.iter().zip(&single).all(|(&a, &b)| same(a, b)));
        assert!(threaded.iter().any(|v| v.is_nan()) && threaded.iter().any(|v| !v.is_nan()));
    }
}
