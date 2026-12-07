//! Polygon rasterisation by cell centre, as GDAL's `GDALRasterizeGeometries`
//! does without `ALL_TOUCHED` (and so as `terra::rasterize()` does), and
//! GDAL's proximity (`terra::distance()` on planar rasters).

use std::collections::TryReserveError;

/// A feature: one or more rings in pixel/line coordinates (x right, y down),
/// filled together by the even-odd rule. Rings may repeat their first point.
pub type Feature = Vec<Vec<(f64, f64)>>;

/// Fill one feature into `mask` (row-major, `rows` x `cols`).
///
/// A cell is filled when its centre lies inside the feature. On each row,
/// the centre line `y + 0.5` meets the rings' edges at sorted crossings, and
/// cells from `floor(x1 + 0.5)` up to but not including `floor(x2 + 0.5)`
/// are filled between each pair of crossings.
pub fn fill_feature(mask: &mut [bool], rows: usize, cols: usize, rings: &[Vec<(f64, f64)>]) {
    debug_assert_eq!(mask.len(), rows * cols);
    let points = rings.iter().flatten();
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(_, y) in points {
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    if rows == 0 || cols == 0 || !ymin.is_finite() || !ymax.is_finite() {
        return;
    }
    // GDAL truncates toward zero here, then clamps to the raster.
    let first = (ymin as i64).max(0);
    let last = (ymax as i64).min(rows as i64 - 1);
    let maxx = cols as i64 - 1;
    let mut fill = |row: i64, x1: i64, x2: i64| {
        // Fills cells x1..=x2 of `row`, clipped to the raster.
        let (a, b) = (x1.max(0), x2.min(maxx));
        if a <= b {
            let start = row as usize * cols;
            mask[start + a as usize..=start + b as usize].fill(true);
        }
    };

    let mut crossings: Vec<f64> = Vec::new();
    for row in first..=last {
        let dy = row as f64 + 0.5;
        crossings.clear();
        for ring in rings {
            let n = ring.len();
            for i in 0..n {
                let (x_a, y_a) = ring[if i == 0 { n - 1 } else { i - 1 }];
                let (x_b, y_b) = ring[i];
                if (y_a < dy && y_b < dy) || (y_a > dy && y_b > dy) {
                    continue;
                }
                let (dy1, dy2, dx1, dx2) = if y_a < y_b {
                    (y_a, y_b, x_a, x_b)
                } else if y_a > y_b {
                    (y_b, y_a, x_b, x_a)
                } else {
                    // A horizontal edge on the centre line. GDAL fills it
                    // when it runs right to left, and skips it otherwise.
                    if x_a > x_b {
                        let h1 = (x_b + 0.5).floor() as i64;
                        let h2 = (x_a + 0.5).floor() as i64;
                        if h1 <= maxx && h2 > 0 {
                            fill(row, h1, h2 - 1);
                        }
                    }
                    continue;
                };
                if dy < dy2 && dy >= dy1 {
                    crossings.push((dy - dy1) * (dx2 - dx1) / (dy2 - dy1) + dx1);
                }
            }
        }
        crossings.sort_by(f64::total_cmp);
        for pair in crossings.chunks_exact(2) {
            let x1 = (pair[0] + 0.5).floor() as i64;
            let x2 = (pair[1] + 0.5).floor() as i64;
            if x1 <= maxx && x2 >= 0 {
                fill(row, x1, x2 - 1);
            }
        }
    }
}

/// Rasterise features onto a `rows` x `cols` grid: a cell is `true` when
/// its centre lies in any feature.
///
/// # Errors
///
/// When the grid cannot be allocated.
pub fn rasterise(
    features: &[Feature],
    rows: usize,
    cols: usize,
) -> Result<Vec<bool>, TryReserveError> {
    let mut mask = zeroed(cells(rows, cols)?, false)?;
    for feature in features {
        fill_feature(&mut mask, rows, cols, feature);
    }
    Ok(mask)
}

fn cells(rows: usize, cols: usize) -> Result<usize, TryReserveError> {
    // An impossible reservation reports overflow as an allocation error.
    rows.checked_mul(cols)
        .ok_or_else(|| Vec::<u8>::new().try_reserve(usize::MAX).unwrap_err())
}

fn zeroed<T: Clone>(n: usize, value: T) -> Result<Vec<T>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)?;
    v.resize(n, value);
    Ok(v)
}

/// Distance from each cell to the nearest `true` cell of `mask`, in cells,
/// as GDAL's `GDALComputeProximity()` measures it (and so `terra::distance()`
/// on a planar raster).
///
/// GDAL does not compute an exact Euclidean transform. It sweeps the grid
/// down and then up, each row left to right and right to left, and offers
/// each cell only the nearest targets already found for its neighbours.
/// Distances are stored as `f32`. Cells beyond `rows + cols` of every target
/// are `None`; with any target in the grid, no cell is.
///
/// # Errors
///
/// When the result cannot be allocated.
pub fn proximity(
    mask: &[bool],
    rows: usize,
    cols: usize,
) -> Result<Vec<Option<f32>>, TryReserveError> {
    debug_assert_eq!(mask.len(), rows * cols);
    let mut out = zeroed(cells(rows, cols)?, -1.0_f32)?;
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let max_dist = (rows + cols) as f64;
    let mut near: Vec<Option<(i64, i64)>> = zeroed(cols, None)?;
    for row in 0..rows {
        let line = &mask[row * cols..(row + 1) * cols];
        let prox = &mut out[row * cols..(row + 1) * cols];
        proximity_line(line, &mut near, row as i64, true, max_dist, prox);
        proximity_line(line, &mut near, row as i64, false, max_dist, prox);
    }
    near.fill(None);
    for row in (0..rows).rev() {
        let line = &mask[row * cols..(row + 1) * cols];
        let prox = &mut out[row * cols..(row + 1) * cols];
        proximity_line(line, &mut near, row as i64, false, max_dist, prox);
        proximity_line(line, &mut near, row as i64, true, max_dist, prox);
    }
    let mut result = zeroed(out.len(), None)?;
    for (r, d) in result.iter_mut().zip(out) {
        *r = (d >= 0.0).then_some(d);
    }
    Ok(result)
}

/// One pass along a row: GDAL's `ProcessProximityLine()`.
fn proximity_line(
    line: &[bool],
    near: &mut [Option<(i64, i64)>],
    row: i64,
    forward: bool,
    max_dist: f64,
    prox: &mut [f32],
) {
    let n = line.len();
    let sq = |(x, y): (i64, i64), px: usize| {
        let (dx, dy) = ((x - px as i64) as f64, (y - row) as f64);
        dx * dx + dy * dy
    };
    let reach = max_dist.max(n as f64);
    for step in 0..n {
        let i = if forward { step } else { n - 1 - step };
        if line[i] {
            prox[i] = 0.0;
            near[i] = Some((i as i64, row));
            continue;
        }
        let mut best = reach * reach * 2.0;
        // The target found for this column on the row before.
        if let Some(p) = near[i] {
            let d = sq(p, i);
            if d < best {
                best = d;
            } else {
                near[i] = None;
            }
        }
        // The previous cell on this row, then the cell ahead of it: GDAL's
        // "top right", which on this row already holds the last pass's target.
        let last = if forward {
            i.checked_sub(1)
        } else {
            (i + 1 < n).then_some(i + 1)
        };
        let ahead = if forward {
            (i + 1 < n).then_some(i + 1)
        } else {
            i.checked_sub(1)
        };
        for k in [last, ahead].into_iter().flatten() {
            if let Some(p) = near[k] {
                let d = sq(p, i);
                if d < best {
                    best = d;
                    near[i] = Some(p);
                }
            }
        }
        if near[i].is_some()
            && best <= max_dist * max_dist
            && (prox[i] < 0.0 || best < f64::from(prox[i] * prox[i]))
        {
            prox[i] = best.sqrt() as f32;
        }
    }
}
