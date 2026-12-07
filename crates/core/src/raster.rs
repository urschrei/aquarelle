//! Polygon rasterisation by cell centre, as GDAL's `GDALRasterizeGeometries`
//! does without `ALL_TOUCHED` (and so as `terra::rasterize()` does), and
//! GDAL's proximity (`terra::distance()` on planar rasters).

use std::collections::TryReserveError;

/// A feature: one or more rings in pixel/line coordinates (x right, y down),
/// filled together by the even-odd rule. Rings may repeat their first point.
pub type Feature = Vec<Vec<(f64, f64)>>;

/// C's `static_cast<int>(f)` as x86-64 computes it: truncation, and
/// `i32::MIN` when the result does not fit (C leaves that case undefined).
fn c_int(f: f64) -> i32 {
    let t = f.trunc();
    if (-2_147_483_648.0..=2_147_483_647.0).contains(&t) {
        t as i32
    } else {
        i32::MIN
    }
}

/// Whether a ring runs clockwise, by GDAL's `OGRLineString::isClockwise()`
/// (y up). The ring repeats its first point at its end.
///
/// GDAL turns at the lowest, rightmost vertex; where that is ambiguous (a
/// repeated vertex, or a neighbour within 1e-5 on both axes) or the turn is
/// straight, it falls back to the sign of the shoelace sum.
pub fn is_clockwise(ring: &[(f64, f64)]) -> bool {
    const EPSILON: f64 = 1e-5;
    let n = ring.len();
    if n < 2 {
        return true;
    }
    let near =
        |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < EPSILON && (a.1 - b.1).abs() < EPSILON;
    let mut fallback = false;
    let mut v = 0;
    for i in 1..n - 1 {
        let (p, q) = (ring[i], ring[v]);
        if p.1 < q.1 || (p.1 == q.1 && p.0 > q.0) {
            v = i;
            fallback = false;
        } else if p.1 == q.1 && p.0 == q.0 {
            fallback = true;
        }
    }
    let prev = if v == 0 { n - 2 } else { v - 1 };
    let next = if v + 1 >= n - 1 { 0 } else { v + 1 };
    let (pv, pp, pn) = (ring[v], ring[prev], ring[next]);
    fallback |= near(pp, pv) || near(pn, pv);
    let (dx0, dy0) = (pp.0 - pv.0, pp.1 - pv.1);
    let (dx1, dy1) = (pn.0 - pv.0, pn.1 - pv.1);
    let cross = dx1 * dy0 - dx0 * dy1;
    if !fallback {
        if cross > 0.0 {
            return false;
        } else if cross < 0.0 {
            return true;
        }
    }
    let mut sum = ring[0].0 * (ring[1].1 - ring[n - 1].1);
    for i in 1..n - 1 {
        sum += ring[i].0 * (ring[i + 1].1 - ring[i - 1].1);
    }
    sum += ring[n - 1].0 * (ring[0].1 - ring[n - 2].1);
    sum < 0.0
}

/// A ring in map coordinates (y up) as GDAL hands it to the scanline
/// filler: turned clockwise, as `GDALCollectRingsFromGeometry()` turns
/// every ring, then mapped to pixel/line space by `(x - xmin) / xres` and
/// `(ymax - y) / yres`, computed as GDAL's inverse geotransform does.
pub fn to_pixels(
    ring: &[(f64, f64)],
    xmin: f64,
    ymax: f64,
    xres: f64,
    yres: f64,
) -> Vec<(f64, f64)> {
    let map = |&(x, y): &(f64, f64)| {
        (
            -xmin / xres + x * (1.0 / xres),
            -ymax / -yres + y * (1.0 / -yres),
        )
    };
    if is_clockwise(ring) {
        ring.iter().map(map).collect()
    } else {
        ring.iter().rev().map(map).collect()
    }
}

/// Fill one feature into `mask` (row-major, `rows` x `cols`).
///
/// A cell is filled when its centre lies inside the feature. On each row,
/// the centre line `y + 0.5` meets the rings' edges at sorted crossings, and
/// cells from `floor(x1 + 0.5)` up to but not including `floor(x2 + 0.5)`
/// are filled between each pair of crossings. Like GDAL, the first and last
/// rows and the crossings are cast to C `int`s, which on x86-64 turns values
/// beyond its range into `i32::MIN`. The order of each ring's points
/// matters where an edge lies along a centre line: see [`to_pixels`].
pub fn fill_feature(mask: &mut [bool], rows: usize, cols: usize, rings: &[Vec<(f64, f64)>]) {
    debug_assert_eq!(mask.len(), rows * cols);
    // As GDAL finds them: from the first point, by `<` and `>`.
    let mut points = rings.iter().flatten();
    let Some(&(_, y0)) = points.next() else {
        return;
    };
    let (mut ymin, mut ymax) = (y0, y0);
    for &(_, y) in points {
        if y < ymin {
            ymin = y;
        }
        if y > ymax {
            ymax = y;
        }
    }
    if rows == 0 || cols == 0 {
        return;
    }
    let first = i64::from(c_int(ymin)).max(0);
    let last = i64::from(c_int(ymax)).min(rows as i64 - 1);
    let maxx = cols as i64 - 1;
    let mut fill = |row: i64, x1: i64, x2: i64| {
        // Fills cells x1..=x2 of `row`, clipped to the raster.
        let (a, b) = (x1.max(0), x2.min(maxx));
        if a <= b {
            let start = row as usize * cols;
            mask[start + a as usize..=start + b as usize].fill(true);
        }
    };

    let mut crossings: Vec<i32> = Vec::new();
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
                        let h1 = i64::from(c_int((x_b + 0.5).floor()));
                        let h2 = i64::from(c_int((x_a + 0.5).floor()));
                        if h1 <= maxx && h2 > 0 {
                            fill(row, h1, h2 - 1);
                        }
                    }
                    continue;
                };
                if dy < dy2 && dy >= dy1 {
                    let x = (dy - dy1) * (dx2 - dx1) / (dy2 - dy1) + dx1;
                    crossings.push(c_int((x + 0.5).floor()));
                }
            }
        }
        crossings.sort_unstable();
        for pair in crossings.chunks_exact(2) {
            let (x1, x2) = (i64::from(pair[0]), i64::from(pair[1]));
            if x1 <= maxx && x2 > 0 {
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
