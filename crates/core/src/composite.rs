//! RGBA images laid over one another, as Porter and Duff's "over".
//!
//! Images are straight (not premultiplied) RGBA bytes, row-major. Each is
//! laid over those before it, cell by cell, in double precision, and the
//! result is rounded to bytes once, as R's `rgb()` rounds. The output is
//! computed in bands of rows on their own, so it does not depend on the
//! number of threads.
//!
//! A clear cell has no colour of its own, but a resampler that does not
//! premultiply by opacity, as Matplotlib's before 3.11, mixes its colour
//! into the paint beside it. So a clear cell that an image covers takes
//! the colour of one such image: the one whose centre is nearest, measured
//! in the image's own height and width. Paint lies inside its image, so
//! the edge of paint in one colour is clear in that colour.

use std::collections::TryReserveError;

use crate::parallel;

/// The name of the threads that do compositing.
const THREAD_NAME: &str = "aq-composite";

/// An image placed on the output grid.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    /// `rows * cols * 4` bytes of straight RGBA, row-major.
    pub rgba: &'a [u8],
    /// Rows of the image.
    pub rows: usize,
    /// Columns of the image.
    pub cols: usize,
    /// The output row of its first row.
    pub row: usize,
    /// The output column of its first column.
    pub col: usize,
}

/// Lay `images` over one another, in order, on a transparent grid of
/// `rows` by `cols` cells, on at most `threads` threads. Returns straight
/// RGBA bytes. A clear cell has the colour of the image covering it whose
/// centre is nearest; a cell no image covers is transparent black.
///
/// # Errors
///
/// Fails when the output cannot be allocated.
///
/// # Panics
///
/// If an image's bytes are not `rows * cols * 4` long, or it does not lie
/// within the output.
pub fn over(
    images: &[Image],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<Vec<u8>, TryReserveError> {
    for image in images {
        assert_eq!(image.rgba.len(), image.rows * image.cols * 4);
        assert!(image.row + image.rows <= rows && image.col + image.cols <= cols);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(rows.saturating_mul(cols).saturating_mul(4))?;
    out.resize(rows * cols * 4, 0);
    if cols == 0 {
        return Ok(out);
    }
    let height = (parallel::TASK_CELLS / cols).max(1);
    let tasks: Vec<_> = out.chunks_mut(height * cols * 4).enumerate().collect();
    parallel::run(
        THREAD_NAME,
        tasks,
        parallel::threads_for(rows * cols, threads),
        |(k, block)| {
            band(images, k * height, cols, block);
        },
    );
    Ok(out)
}

/// Lay the images over one another in the rows from `top` that `block`
/// holds.
fn band(images: &[Image], top: usize, cols: usize, block: &mut [u8]) {
    let bottom = top + block.len() / (cols * 4);
    // Premultiplied colour and opacity.
    let mut sum = vec![0.0f64; block.len()];
    // The distance to the centre of the image whose colour each cell has.
    let mut near = vec![f64::INFINITY; block.len() / 4];
    let mut across = Vec::new();
    for image in images {
        let (start, stop) = (image.row.max(top), (image.row + image.rows).min(bottom));
        if start >= stop {
            continue;
        }
        across.clear();
        across.extend((0..image.cols).map(|j| offset(j, image.cols).powi(2)));
        for r in start..stop {
            let down = offset(r - image.row, image.rows).powi(2);
            let at = (r - top) * cols + image.col;
            let src = &image.rgba[(r - image.row) * image.cols * 4..][..image.cols * 4];
            let dst = &mut sum[at * 4..][..image.cols * 4];
            let out = &mut block[at * 4..][..image.cols * 4];
            let far = &mut near[at..][..image.cols];
            let (src, dst) = (src.as_chunks::<4>().0, dst.as_chunks_mut::<4>().0);
            let cells = src.iter().zip(dst).zip(out.as_chunks_mut::<4>().0);
            for (((s, d), o), (n, x)) in cells.zip(far.iter_mut().zip(&across)) {
                let a = BYTE_SHARE[usize::from(s[3])];
                let keep = 1.0 - a;
                for c in 0..3 {
                    d[c] = BYTE_SHARE[usize::from(s[c])] * a + d[c] * keep;
                }
                d[3] = a + d[3] * keep;
                let distance = x + down;
                if distance <= *n {
                    *n = distance;
                    o[..3].copy_from_slice(&s[..3]);
                }
            }
        }
    }
    let (cells, bytes) = (sum.as_chunks::<4>().0, block.as_chunks_mut::<4>().0);
    for (s, d) in cells.iter().zip(bytes) {
        let a = s[3];
        if a > 0.0 {
            for c in 0..3 {
                d[c] = byte(s[c] / a);
            }
        }
        d[3] = byte(a);
    }
}

/// Each byte as a share of 255: the quotients `f64::from(b) / 255.0`
/// gives, without a division for each channel of each cell.
const BYTE_SHARE: [f64; 256] = {
    let mut share = [0.0; 256];
    let mut b = 0;
    while b < 256 {
        share[b] = b as f64 / 255.0;
        b += 1;
    }
    share
};

/// How far the middle of cell `k` of `n` lies from the middle of all `n`,
/// as a share of `n`.
fn offset(k: usize, n: usize) -> f64 {
    (k as f64 + 0.5) / n as f64 - 0.5
}

/// A value in [0, 1] as a byte, rounded half up, as R's `rgb()`; values
/// rounding error took past either end are clamped.
fn byte(v: f64) -> u8 {
    (255.0 * v.clamp(0.0, 1.0) + 0.5).floor() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(rgba: &[u8], rows: usize, cols: usize, row: usize, col: usize) -> Image<'_> {
        Image {
            rgba,
            rows,
            cols,
            row,
            col,
        }
    }

    #[test]
    fn opaque_images_cover_those_below() {
        let red = [255, 0, 0, 255].repeat(4);
        let blue = [0, 0, 255, 255].repeat(2);
        let images = [image(&red, 2, 2, 0, 0), image(&blue, 1, 2, 1, 1)];
        let out = over(&images, 2, 3, 1).unwrap();
        #[rustfmt::skip]
        let want = [
            255, 0, 0, 255,  255, 0, 0, 255,  0, 0, 0, 0,
            255, 0, 0, 255,  0, 0, 255, 255,  0, 0, 255, 255,
        ];
        assert_eq!(out, want);
    }

    #[test]
    fn half_over_half_is_three_quarters() {
        let white = [255, 255, 255, 128];
        let black = [0, 0, 0, 128];
        let out = over(
            &[image(&white, 1, 1, 0, 0), image(&black, 1, 1, 0, 0)],
            1,
            1,
            1,
        )
        .unwrap();
        let a1 = 128.0 / 255.0;
        let alpha: f64 = a1 + a1 * (1.0 - a1);
        assert_eq!(out[3], byte(alpha));
        // White below a half-transparent black: grey.
        assert_eq!(out[0], byte(a1 * (1.0 - a1) / alpha));
    }

    #[test]
    fn clear_cells_take_the_colour_of_the_nearest_image() {
        // Red over columns 0 to 3 and blue over 2 to 5, clear but for one
        // painted cell each; column 6 is covered by neither.
        let mut red = [255, 0, 0, 0].repeat(8);
        let mut blue = [0, 0, 255, 0].repeat(8);
        red[3] = 255;
        blue[4 * 7 + 3] = 255;
        let images = [image(&red, 2, 4, 0, 0), image(&blue, 2, 4, 0, 2)];
        let out = over(&images, 2, 7, 1).unwrap();
        #[rustfmt::skip]
        let want = [
            255, 0, 0, 255,  255, 0, 0, 0,  255, 0, 0, 0,  0, 0, 255, 0,
            0, 0, 255, 0,  0, 0, 255, 0,  0, 0, 0, 0,
            255, 0, 0, 0,  255, 0, 0, 0,  255, 0, 0, 0,  0, 0, 255, 0,
            0, 0, 255, 0,  0, 0, 255, 255,  0, 0, 0, 0,
        ];
        assert_eq!(out, want);
    }

    #[test]
    fn paint_in_one_colour_is_that_colour_where_clear() {
        let colour = [217u8, 178, 90];
        let rgba = |n: usize, k: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let a = [0, 0, 40, 255, 128][(i * k) % 5];
                    [colour[0], colour[1], colour[2], a]
                })
                .collect()
        };
        let (a, b) = (rgba(30 * 20, 3), rgba(25 * 25, 7));
        let images = [image(&a, 30, 20, 0, 0), image(&b, 25, 25, 10, 12)];
        let out = over(&images, 40, 40, 2).unwrap();
        for (k, cell) in out.as_chunks::<4>().0.iter().enumerate() {
            let (r, c) = (k / 40, k % 40);
            let covered = (r < 30 && c < 20) || ((10..35).contains(&r) && (12..37).contains(&c));
            let want = if covered { colour } else { [0; 3] };
            assert_eq!(cell[..3], want, "cell {r}, {c}");
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let a: Vec<u8> = (0..300 * 200 * 4).map(|k| (k * 7 % 251) as u8).collect();
        let b: Vec<u8> = (0..100 * 150 * 4).map(|k| (k * 13 % 253) as u8).collect();
        let images = [image(&a, 300, 200, 0, 10), image(&b, 100, 150, 120, 0)];
        assert_eq!(
            over(&images, 300, 210, 1).unwrap(),
            over(&images, 300, 210, 6).unwrap()
        );
    }

    #[test]
    fn byte_shares_are_each_byte_over_255() {
        for b in 0..=255u8 {
            assert_eq!(
                BYTE_SHARE[usize::from(b)].to_bits(),
                (f64::from(b) / 255.0).to_bits()
            );
        }
    }
}
