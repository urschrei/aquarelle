# Reference outputs from R, for aquarelle's parity tests.
#
# Usage: Rscript scripts/r-fixtures.R PATH/TO/ggwatercolor tests/fixtures/r
#
# Needs R >= 4.3 with ambient, cli, jsonlite, rlang, sf, terra and withr.
# Sources ggwatercolor's engine files directly, so ggplot2 and S7 are not
# needed.
# Each array is written as gzipped little-endian float64 in row-major
# order; manifest.json records shapes and versions.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
src <- args[[1]]
out <- args[[2]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

for (f in c(
  "utils.R", "noise.R", "distance.R", "colour.R", "paint.R", "paint-grob.R",
  "paint-settings.R", "wash.R", "wash-grob.R", "brush.R", "brush-grob.R",
  "hachure.R", "hachure-grob.R", "page-shapes.R", "draw-key.R"
)) {
  source(file.path(src, "R", f))
}
# element-paper.R needs S7 for its theme element; only paper_raster() is used.
for (e in parse(file.path(src, "R", "element-paper.R"))) {
  if (is.call(e) && identical(e[[2]], as.name("paper_raster"))) eval(e)
}

# geom-point-watercolor.R needs ggplot2 for its geom; only its settings are
# used. ggplot2's .pt is 72.27 / 25.4, so a point's radius is 3/8 of its size.
for (e in parse(file.path(src, "R", "geom-point-watercolor.R"))) {
  if (is.call(e) && identical(e[[2]], as.name("point_paint_settings"))) eval(e)
}
point_radius <- function(size) size * 0.75 / 2

# Base R has %||% from 4.4; ggwatercolor imports it from rlang.
if (!exists("%||%")) `%||%` <- rlang::`%||%`

manifest <- list()

save_array <- function(name, x, ...) {
  # Extra arguments must be named in full: R matches prefixes of `name`.
  stopifnot(is.character(name))
  x <- if (is.matrix(x)) x else matrix(x, nrow = 1)
  storage.mode(x) <- "double"
  con <- gzfile(file.path(out, paste0(name, ".f64.gz")), "wb")
  writeBin(as.vector(t(x)), con, size = 8, endian = "little")
  close(con)
  manifest[[name]] <<- c(list(shape = dim(x)), list(...))
}

# ---- R's generator ------------------------------------------------------

for (seed in c(1L, 42L, 1929L, -7L, 0L, 2147483647L)) {
  set.seed(seed)
  # 700 draws cross the first refill of the 624-word state.
  u <- runif(700)
  s <- sample(.Machine$integer.max, 25)
  save_array(sprintf("rng_runif_%s", seed), u, seed = seed)
  save_array(sprintf("rng_sample_%s", seed), s, seed = seed)
}
set.seed(3)
save_array("rng_runif_bounds", runif(50, -2.5, 7), seed = 3, min = -2.5, max = 7)
set.seed(11)
save_array("rng_sample_small", replicate(40, sample.int(1000L, 1)), seed = 11, population = 1000)

# Populations at the edges of R's code paths: powers of two (rbits),
# and 1e7 (above it, sample.int() switches to its hashing path).
populations <- c(1, 2, 3, 65535, 65536, 65537, 1e7, 1e7 + 1, 2^30, 2^30 + 1, 2^31 - 1)
set.seed(23)
save_array("rng_sample_edges", t(sapply(populations, \(n) replicate(8, sample.int(n, 1)))),
  seed = 23, populations = populations
)

unit_seeds <- c(1929, 0, -7, -2147483647, 2147483647, 2147483646)
save_array("unit_seed", t(sapply(unit_seeds, \(s) sapply(1:5, \(i) unit_seed(s, i)))),
  seeds = unit_seeds
)

# ---- Noise --------------------------------------------------------------

noise_cases <- list(
  list(seed = 1L, dims = c(37, 53), size = 25, fractal = "fbm"),
  list(seed = 2024L, dims = c(64, 40), size = 3.2, fractal = "none"),
  list(seed = -5L, dims = c(20, 90), size = 140, fractal = "fbm")
)
for (i in seq_along(noise_cases)) {
  k <- noise_cases[[i]]
  set.seed(k$seed)
  x <- ambient::noise_simplex(k$dims, frequency = 1 / k$size, fractal = k$fractal, octaves = 4)
  save_array(sprintf("noise_simplex_%d", i), x, seed = k$seed, size = k$size, fractal = k$fractal)
}

gx <- seq(-6, 6, by = 0.5)
gy <- rev(gx) * 0.7
save_array("gen_simplex", ambient::gen_simplex(gx, gy, frequency = 1.3, seed = 99L),
  xs = gx, ys = gy, frequency = 1.3, seed = 99
)

ex <- c(-0, -1, -2, -2^31, 2^31, 2^32, 1e15, 1e300, -1e300, NaN, Inf, -Inf, 0.5)
save_array("gen_simplex_extreme", ambient::gen_simplex(ex, rev(ex), frequency = 1, seed = -5L),
  xs = ex, seed = -5
)

fields <- with_optional_seed(77, list(
  reach = reach_field(c(30, 45), 12.5),
  white = grain_field(c(30, 45), 0.8),
  grain = grain_field(c(30, 45), 3)
))
save_array("field_reach", fields$reach, seed = 77, size = 12.5)
save_array("field_white", fields$white, seed = 77, size = 0.8)
save_array("field_grain", fields$grain, seed = 77, size = 3)

# ---- Shapes on a frame --------------------------------------------------

blob <- function(cx, cy, r, phase) {
  t <- seq(0, 2 * pi, length.out = 61)[-61]
  rr <- r * (1 + 0.25 * sin(3 * t + phase) + 0.1 * sin(7 * t + 2 * phase))
  ring <- cbind(cx + rr * cos(t), cy + rr * sin(t))
  rbind(ring, ring[1, ])
}
hole <- blob(14, 15, 3, 1)[61:1, ]
shapes <- sf::st_sfc(
  sf::st_polygon(list(blob(14, 15, 9, 0.3), hole)),
  sf::st_polygon(list(blob(31, 11, 5, 2.1)))
)
land <- sf::st_sfc(sf::st_polygon(list(blob(30, 24, 4, 0.7))))
manifest$shapes_wkt <- sf::st_as_text(shapes, digits = 17)
manifest$land_wkt <- sf::st_as_text(land, digits = 17)

frame <- wash_frame(c(40, 30), pad = 1.4, dpi = 150)
manifest$frame <- frame
mask <- rasterise_shapes(shapes, frame)
save_array("frame_mask", mask)
save_array("frame_mask_first", rasterise_shapes(shapes[1], frame))
save_array("distance_out", distance_field(mask))

# prod() multiplies in a long double: sizes where that changes the product,
# and so the capped dpi in its last bit.
set.seed(254)
dpi_cases <- list()
while (length(dpi_cases) < 200) {
  size <- runif(2, 10, 4000)
  dpi <- runif(1, 50, 1200)
  x <- size / 25.4 * dpi
  if (prod(x) != x[[1]] * x[[2]]) {
    dpi_cases[[length(dpi_cases) + 1]] <- list(
      size = size, dpi = dpi, capped = suppressWarnings(capped_dpi(size, dpi))
    )
  }
}
manifest$capped_dpi_cases <- dpi_cases

# Windows around infinite bounds, which R clamps to the frame.
inf_frame <- list(cell = 0.5, dims = c(20L, 30L), xmin = 0, xmax = 15, ymin = 0, ymax = 10)
inf_bounds <- list(c(-Inf, 2, 5, 7), c(3, -Inf, 5, Inf), c(-Inf, -Inf, Inf, Inf), c(Inf, 2, Inf, 3), c(2, 2, 3, 1e300))
manifest$window_inf <- list(
  frame = inf_frame,
  # JSON has no infinities: as strings, for Python's float().
  bounds = lapply(inf_bounds, as.character),
  windows = lapply(inf_bounds, function(b) {
    w <- window_frame(inf_frame, c(xmin = b[1], ymin = b[2], xmax = b[3], ymax = b[4]), 0.7)
    if (is.null(w)) NULL else list(rows = w$rows, cols = w$cols)
  })
)

# Units are keyed by paste(fill, alpha): alpha to 15 significant digits.
unit_alpha <- c(0.1, 0.10000000000000002, 0.30000000000000004, 0.1, 0, -0, 0.123456789012345678, 0.123456789012349)
unit_fill <- c("#000000", "#000000", "#000000", "#FFFFFF", "#000000", "#000000", "#000000", "#000000")
manifest$paint_units <- list(
  fill = unit_fill,
  alpha = sprintf("%.17g", unit_alpha),
  units = lapply(paint_units(unit_fill, unit_alpha, "fill"), function(u) u - 1L)
)
save_array("distance_in", distance_field(!mask))

cell <- frame$cell
paint_cases <- list(
  list(alpha = 0.5, pooling = 0.25, pooling_size = 12, rim = 0.25, rim_width = 0.5,
       wobble = 0.4, wobble_size = 2.5, granulation = 0.35, grain_size = 0.25, seed = 1929),
  list(alpha = 0.8, pooling = 0.6, pooling_size = 4, rim = 0, rim_width = 1,
       wobble = 0, wobble_size = 1, granulation = 1.2, grain_size = 0.1, seed = 7)
)
for (i in seq_along(paint_cases)) {
  k <- paint_cases[[i]]
  a <- paint_alpha(
    mask,
    alpha = k$alpha, pooling = k$pooling, pooling_size = k$pooling_size / cell,
    rim = k$rim, rim_width = k$rim_width / cell, wobble = k$wobble / cell,
    wobble_size = k$wobble_size / cell, granulation = k$granulation,
    grain_size = k$grain_size / cell, seed = k$seed
  )
  do.call(save_array, c(list(sprintf("paint_alpha_%d", i), a), k))
}

dry <- dry_cells(land, c(1, 1), frame, tolerance = 0.5)
save_array("dry_mask", dry)
first <- rasterise_shapes(shapes[1], frame)
for (direction in c("out", "in", "both")) {
  a <- shape_wash_alpha(
    first,
    blocked = mask | dry, dry = dry, direction = direction,
    width = 4 / cell, alpha = 0.75, fade = 1.6, roughness = 0.6,
    reach_size = 1.75 * 4 / cell, granulation = 0.5, grain_size = 0.25 / cell,
    seed = 1929
  )
  save_array(sprintf("wash_%s", direction), a, direction = direction, seed = 1929)
}

# ---- Colour -------------------------------------------------------------

colours <- c("#B9794F", "#4E9DB5", "#D9B25A", "#7A4A2A", "red", "white", "black", "#00FF00")
grey <- grDevices::col2rgb(to_grey(colours))
manifest$to_grey <- list(input = colours, output = to_grey(colours))
# Every colour on a grid of 16 levels per channel, and random colours.
levels <- seq(0, 255, by = 17)
set.seed(8)
bytes <- rbind(
  as.matrix(expand.grid(levels, levels, levels)),
  matrix(sample(0:255, 3 * 3000, replace = TRUE), ncol = 3)
)
save_array("to_grey_in", bytes)
save_array("to_grey_out", t(grDevices::col2rgb(to_grey(grDevices::rgb(bytes, maxColorValue = 255)))))

window_a <- window_frame(frame, c(xmin = 4, ymin = 5, xmax = 24, ymax = 25), pad = 1.4)
window_b <- window_frame(frame, c(xmin = 20, ymin = 3, xmax = 37, ymax = 18), pad = 1.4)
manifest$windows <- list(a = window_a, b = window_b)
layers <- list(
  list(alpha = paint_alpha(rasterise_shapes(shapes[1], window_a), alpha = 0.6, seed = 1),
       colour = "#B9794F", window = window_a),
  list(alpha = paint_alpha(rasterise_shapes(shapes[2], window_b), alpha = 0.5, seed = 2),
       colour = "#4E9DB5", window = window_b)
)
save_array("multiply_layer_a", layers[[1]]$alpha)
save_array("multiply_layer_b", layers[[2]]$alpha)
blended <- multiply_layers(layers)
rgba <- grDevices::col2rgb(blended$raster, alpha = TRUE)
dims <- dim(blended$raster)
for (channel in 1:4) {
  # as.raster stores by row; col2rgb reads in that order.
  save_array(sprintf("multiply_rgba_%d", channel), matrix(rgba[channel, ], nrow = dims[[1]], byrow = TRUE))
}
manifest$multiply <- list(rows = blended$rows, cols = blended$cols)

# ---- Grobs: what is drawn for a panel of known size ---------------------

# Each child raster is saved as rows x (4 * cols) RGBA bytes, with its frame
# in mm from the panel's bottom left.
save_children <- function(name, grob) {
  kids <- grob$children
  frames <- list()
  for (k in seq_along(kids)) {
    kid <- kids[[k]]
    rgba <- grDevices::col2rgb(kid$raster, alpha = TRUE)
    dims <- dim(kid$raster)
    save_array(
      sprintf("%s_%d", name, k),
      matrix(as.vector(rgba), nrow = dims[[1]], byrow = TRUE)
    )
    frames[[k]] <- list(
      x = as.numeric(kid$x), y = as.numeric(kid$y),
      width = as.numeric(kid$width), height = as.numeric(kid$height)
    )
  }
  manifest[[name]] <<- list(children = length(kids), frames = frames)
}

grDevices::pdf(NULL, width = 6, height = 5)
grid::pushViewport(grid::viewport(width = grid::unit(80, "mm"), height = grid::unit(60, "mm")))
panel_mm <- c(
  grid::convertWidth(grid::unit(1, "npc"), "mm", valueOnly = TRUE),
  grid::convertHeight(grid::unit(1, "npc"), "mm", valueOnly = TRUE)
)
manifest$panel_mm <- panel_mm
# The fixture shapes, scaled into npc of a 45 x 35 area.
npc <- c(shapes, land) * diag(c(1 / 45, 1 / 35))
manifest$npc_wkt <- sf::st_as_text(npc, digits = 17)
fills <- c("#B9794F", "#4E9DB5", "#B9794F")

grob_cases <- list(
  paint_over = list(by = "feature", blend = "over", monochrome = FALSE, seed = 1929, dpi = 150),
  paint_multiply = list(by = "fill", blend = "multiply", monochrome = FALSE, seed = 7, dpi = 120),
  paint_grey = list(by = "feature", blend = "over", monochrome = TRUE, seed = 11, dpi = 100)
)
for (case in names(grob_cases)) {
  k <- grob_cases[[case]]
  settings <- do.call(paint_settings, k)
  g <- paint_grob(npc, fill = fills, alpha = c(0.5, 0.6, 0.5), settings = settings)
  save_children(case, grid::makeContent(g))
  manifest[[case]]$settings <- k
}

wash_settings <- list(
  width = 3, direction = "both", mask_tolerance = 0.5, monochrome = FALSE,
  fade = 1.6, roughness = 0.6, reach_size = 5, granulation = 0.5,
  grain_size = 0.25, dpi = 120, seed = 1929
)
g <- wash_grob(npc[1:2], fill = c("#4E9DB5", "#D9B25A"), alpha = c(0.75, 0.6),
               settings = wash_settings, mask = npc[3])
save_children("wash_grob", grid::makeContent(g))
manifest$wash_grob$settings <- wash_settings

# Brush strokes: a curve, a path with a gap, a point (no stroke, but it takes
# a seed), and a short line; the paths are in npc.
brush_x <- seq(0.05, 0.95, length.out = 40)
brush_paths <- list(
  cbind(brush_x, 0.5 + 0.3 * sin(brush_x * 7)),
  cbind(c(0.1, 0.4, NA, 0.7, 0.9), c(0.1, 0.3, 0.9, 0.2, 0.15)),
  cbind(c(0.5, 0.5), c(0.5, 0.5)),
  cbind(c(0.2, 0.35), c(0.8, 0.7))
)
manifest$brush_paths <- lapply(brush_paths, \(p) unname(p))
brush_cases <- list(
  brush_grob = list(seed = 2024),
  brush_grob_dry = list(
    width_variation = 0, taper = 0, pigment_variation = 0.5, dry_brush = 0.7,
    monochrome = TRUE, dpi = 150, seed = -77
  )
)
for (case in names(brush_cases)) {
  k <- brush_cases[[case]]
  g <- brush_grob(
    brush_paths,
    colour = c("#4E9DB5", "#B9794F", "#333333", "#D9B25A"),
    alpha = c(0.7, 0.5, 0.7, 0.9),
    width = c(1.2, 2.5, 1, 0.8),
    settings = do.call(brush_settings, k)
  )
  save_children(case, grid::makeContent(g))
  manifest[[case]]$settings <- k
}
grDevices::dev.off()

paper <- paper_raster(c(37, 52), colour = "#F4F3ED", texture = 0.3, grain_size = 2.5, seed = 4)
rgba <- grDevices::col2rgb(paper, alpha = TRUE)
save_array("paper_raster", matrix(as.vector(rgba), nrow = 37, byrow = TRUE))

# ---- R's numerics, as the brush uses them -------------------------------

set.seed(77)
seq_cases <- lapply(seq_len(200), function(i) {
  from <- sample(c(0, runif(1, -50, 50), -runif(1) * 1e-3), 1)
  by <- sample(c(0.5, runif(1, 1e-3, 5), 0.1, 1 / 3), 1)
  to <- from + by * sample(c(runif(1, 0, 300), sample(0:300, 1), 1e-12), 1)
  list(from = from, to = to, by = by, out = seq(from, to, by = by))
})
manifest$seq_cases <- seq_cases

# Interpolation, with unsorted and tied x (ties are averaged with mean()).
approx_cases <- lapply(seq_len(60), function(i) {
  n <- sample(2:12, 1)
  x <- sort(runif(n, -10, 10))
  if (i %% 3 == 0) x <- sample(x)
  if (i %% 4 == 0 && n >= 3) x[[n]] <- x[[1]]
  y <- runif(n, -5, 5) * 10^sample(-3:12, 1)
  xout <- c(sort(runif(20, -12, 12)), x, NaN)
  list(
    x = x, y = y, xout = xout,
    linear = suppressWarnings(stats::approx(x, y, xout)$y),
    spline = suppressWarnings(stats::spline(x, y, xout = xout)$y)
  )
})
manifest$approx_cases <- approx_cases

# Splines of 1 to 5 knots, evaluated at knots in either order and beyond.
spline_cases <- lapply(1:5, function(n) {
  x <- cumsum(runif(n, 0.2, 2))
  y <- runif(n, -1, 1)
  xout <- c(x, rev(x), x[[1]] - 1, x[[n]] + 1, (x[-1] + x[-n]) / 2)
  list(x = x, y = y, xout = xout, out = stats::spline(x, y, xout = xout)$y)
})
manifest$spline_cases <- spline_cases

# ---- Brush and hachure (for later ports) --------------------------------

knots <- seq(-3, 12, by = 1.5)
set.seed(5)
manifest$spline <- list(x = knots, y = runif(length(knots), -1, 1), xout = seq(-2, 11, by = 0.37))
save_array("spline_fmm", stats::spline(manifest$spline$x, manifest$spline$y, xout = manifest$spline$xout)$y)

path <- cbind(seq(10, 90, length.out = 30), 40 + 15 * sin(seq(0, 3, length.out = 30)))
stroke <- brush_alpha(path, width = 9, alpha = 0.7, pigment_variation = 0.6, dry_brush = 0.5, seed = 31)
save_array("brush_alpha", stroke$alpha, xmin = stroke$xmin, ymin = stroke$ymin)
manifest$brush_path <- path

# More strokes, one per code path of brush_alpha().
loop <- cbind(30 + 12 * cos(seq(0, 2.2 * pi, length.out = 40)), 30 + 9 * sin(seq(0, 2.2 * pi, length.out = 40)))
big <- cbind(1e15 + c(0, 0.0625, 0.125, 40, 80), c(5, 5, 5, 20, 6))
brush_cases <- list(
  defaults = list(path = path, args = list(width = 6, seed = 1)),
  flat = list(path = path, args = list(width = 4, width_variation = 0, taper = 0, seed = 2)),
  white_grain = list(path = path[1:12, ], args = list(width = 5, grain_size = 0.8, wobble = 0.5, seed = 3)),
  gappy = list(path = rbind(path[1:5, ], c(NA, 3), path[5, ], path[6:15, ]), args = list(width = 7, pigment_variation = 1, dry_brush = 1, streak_length = 30, seed = 4)),
  short = list(path = cbind(c(5, 5.3), c(5, 5.1)), args = list(width = 3, seed = 5)),
  loop = list(path = loop, args = list(width = 5, variation_size = 25, taper = 8, seed = 6)),
  vertical = list(path = cbind(c(10, 10, 10), c(0, 20, 45)), args = list(width = 8, rim = 1.2, rim_width = 1, seed = 7)),
  big = list(path = big, args = list(width = 5, seed = 8)),
  # A step too small to change the length as a double: lengths tie.
  tiny_step = list(path = cbind(c(0, 40, 40, 60), c(0, 0, 1e-15, 10)), args = list(width = 4, seed = 9))
)
for (case in names(brush_cases)) {
  k <- brush_cases[[case]]
  stroke <- do.call(brush_alpha, c(list(k$path), k$args))
  save_array(paste0("brush_", case), stroke$alpha, xmin = stroke$xmin, ymin = stroke$ymin)
  manifest[[paste0("brush_", case)]]$path <- k$path
  manifest[[paste0("brush_", case)]]$args <- k$args
}
manifest$brush_none <- list(
  point = is.null(brush_alpha(cbind(3, 4), width = 2, seed = 1)),
  repeated = is.null(brush_alpha(cbind(c(3, 3, NA), c(4, 4, 1)), width = 2, seed = 1))
)

z <- outer(seq(-1, 1, length.out = 48), seq(-1, 1, length.out = 64), \(a, b) 900 * exp(-3 * (a^2 + b^2)))
z[1:4, 1:4] <- NA
save_array("hachure_heights", z)
lines <- hachure_lines(z, cell_size = 30, separation = 2, min_slope = 3, min_length = 3, seed = 1929)
save_array("hachure_lines", as.matrix(lines[c("x", "y", "xend", "yend", "slope", "line")]))
save_array("hachure_smooth", smooth_matrix(z, 1.3))

# Hachure cases: rough ground, fractional separation and step, a plateau
# with tied heights (seed order), level ground and a short step budget.
set.seed(77)
rough <- z + matrix(runif(length(z), -40, 40), nrow(z))
rough[20:26, 30:40] <- NA
plateau <- outer(1:30, 1:41, \(i, j) pmin(500, 40 * abs(i - 15) + 25 * abs(j - 20)))
level <- matrix(100, 12, 15)
level[, 9:15] <- rep(seq(100, 160, length.out = 7), each = 12)
hachure_cases <- list(
  rough = list(z = rough, args = list(cell_size = 25, separation = 3.5, min_slope = 5, min_length = 2, step = 0.7, seed = 11)),
  plateau = list(z = plateau, args = list(cell_size = 40, separation = 2, min_slope = 0, min_length = 0, seed = 12)),
  level = list(z = level, args = list(cell_size = 10, separation = 2, min_slope = 1, min_length = 1, seed = 13)),
  budget = list(z = z, args = list(cell_size = 30, separation = 1.5, min_slope = 2, min_length = 0.5, step = 0.25, max_steps = 7, seed = 14))
)
for (case in names(hachure_cases)) {
  k <- hachure_cases[[case]]
  lines <- do.call(hachure_lines, c(list(k$z), k$args))
  save_array(paste0("hachure_", case, "_z"), k$z)
  save_array(paste0("hachure_", case), as.matrix(lines[c("x", "y", "xend", "yend", "slope", "line")]))
  manifest[[paste0("hachure_", case)]]$args <- k$args
}
field <- slope_field(rough, 25)
save_array("hachure_slope", field$slope)
save_array("hachure_dx", field$dx)
save_array("hachure_dy", field$dy)
manifest$hachure_exaggeration <- list(
  z = auto_exaggeration(z, 30, 35),
  rough = auto_exaggeration(rough, 25, 20, prob = 0.9),
  level = auto_exaggeration(matrix(5, 4, 4), 1, 35)
)
lines <- hachure_lines(rough, cell_size = 25, separation = 3.5, min_slope = 5, min_length = 2, step = 0.7, seed = 11)
save_array("hachure_light", light_weight(lines, 315, 0.6))
save_array("hachure_smooth_rough", smooth_matrix(rough, 2.2))

# A hachure grob on an 80 x 60 mm panel: synthetic hills on a 100 m grid in
# Irish Transverse Mercator, a panel inside it, a mask and a clip in npc.
# Each stage is saved: heights on the panel grid, the scale, the
# exaggeration, and the segments drawn.
hills <- outer(
  seq(708000, 700000, length.out = 80), seq(480000, 490000, length.out = 100),
  \(y, x) 300 * exp(-((x - 484000)^2 + (y - 704000)^2) / 2e6) +
    180 * exp(-((x - 487500)^2 + (y - 702500)^2) / 8e5) + 0.004 * (x - 480000)
)
hills[1:6, 90:100] <- NA
elevation <- terra::rast(hills, extent = terra::ext(480000, 490000, 700000, 708000), crs = "EPSG:2157")
hachure_panel <- list(x_range = c(481000, 489000), y_range = c(701000, 707000))
hachure_mask <- sf::st_sfc(sf::st_polygon(list(rbind(c(0.05, 0.05), c(0.3, 0.05), c(0.3, 0.25), c(0.05, 0.25), c(0.05, 0.05)))))
hachure_clip <- sf::st_sfc(sf::st_polygon(list(rbind(c(0.02, 0.02), c(0.98, 0.1), c(0.9, 0.97), c(0.1, 0.9), c(0.02, 0.02)))))
manifest$hachure_grob <- list(
  hills_extent = c(480000, 490000, 700000, 708000),
  x_range = hachure_panel$x_range, y_range = hachure_panel$y_range,
  mask_wkt = sf::st_as_text(hachure_mask, digits = 17),
  clip_wkt = sf::st_as_text(hachure_clip, digits = 17)
)
save_array("hachure_hills", hills)
hachure_settings <- list(
  colour = "#7A4A2A", alpha = 0.85, linewidth = c(0.12, 0.6), separation = 0.5,
  min_slope = 3, steep_slope = 35, exaggeration = "auto", light = 315,
  light_strength = 0.6, smoothing = 0.4, min_length = 1, monochrome = FALSE,
  seed = 1929
)
manifest$hachure_grob$settings <- hachure_settings
grDevices::pdf(NULL, width = 6, height = 5)
grid::pushViewport(grid::viewport(width = grid::unit(80, "mm"), height = grid::unit(60, "mm")))
cell <- hachure_settings$separation / 2
dims <- pmax(2, ceiling(rev(c(80, 60)) / cell))
heights <- panel_heights(elevation, "EPSG:2157", hachure_panel$x_range, hachure_panel$y_range, dims)
save_array("hachure_grob_panel", heights)
# A panel over the unknown corner and past the raster's edge.
save_array("hachure_grob_edge", panel_heights(elevation, "EPSG:2157", c(487300, 491100), c(703900, 708700), c(37, 53)))
heights <- smooth_matrix(clip_heights(mask_heights(heights, hachure_mask), hachure_clip), hachure_settings$smoothing / cell)
save_array("hachure_grob_heights", heights)
manifest$hachure_grob$map_scale <- map_scale("EPSG:2157", hachure_panel$x_range, hachure_panel$y_range, 80)
manifest$hachure_grob$exaggeration <- auto_exaggeration(heights, cell * manifest$hachure_grob$map_scale, 35)
g <- grid::makeContent(hachure_grob(
  terra::wrap(elevation), crs = "EPSG:2157",
  x_range = hachure_panel$x_range, y_range = hachure_panel$y_range,
  settings = hachure_settings, mask = hachure_mask, clip = hachure_clip
))
seg <- g$children[[1]]
save_array("hachure_grob_segments", cbind(
  as.numeric(seg$x0), as.numeric(seg$y0), as.numeric(seg$x1), as.numeric(seg$y1), seg$gp$lwd
))
manifest$hachure_grob$col <- seg$gp$col
manifest$hachure_grob$lineend <- seg$gp$lineend
grDevices::dev.off()

# ---- Charts: discs, strokes, keys and statistics --------------------------

grDevices::pdf(NULL, width = 6, height = 5)
grid::pushViewport(grid::viewport(width = grid::unit(80, "mm"), height = grid::unit(60, "mm")))

# Discs of three sizes, two of them overlapping, and one off the panel's edge.
k <- list(
  x = c(0.2, 0.5, 0.53, 0.98), y = c(0.3, 0.6, 0.62, 0.1),
  size = c(3.5, 6, 2, 4), fill = c("#B9794F", "#4E9DB5", "#B9794F", "#6A8F4E"),
  alpha = c(0.55, 0.6, 0.4, 0.55), seed = 314, dpi = 150
)
g <- paint_grob(
  NULL, fill = k$fill, alpha = k$alpha,
  settings = point_paint_settings(seed = k$seed, dpi = k$dpi),
  page_shapes = page_discs(k$x, k$y, point_radius(k$size))
)
save_children("discs", grid::makeContent(g))
manifest$discs$args <- k

# Strokes of a smooth: a curve and a short bent line.
stroke_x <- seq(0.05, 0.95, length.out = 80)
k <- list(
  paths = list(
    cbind(stroke_x, 0.4 + 0.25 * sin(stroke_x * 5)),
    cbind(c(0.2, 0.3, 0.45), c(0.8, 0.9, 0.85))
  ),
  width = c(1.2, 2.5), fill = c("#4E9DB5", "#9B4E8F"), alpha = c(0.7, 0.5),
  seed = 27, dpi = 150
)
g <- paint_grob(
  NULL, fill = k$fill, alpha = k$alpha,
  settings = stroke_settings(paint_settings(
    pooling = 0.25, pooling_size = 12, rim = 0.1, rim_width = 0.5,
    wobble = 0.25, wobble_size = 2.5, seed = k$seed, dpi = k$dpi
  )),
  page_shapes = page_strokes(k$paths, k$width)
)
save_children("strokes", grid::makeContent(g))
manifest$strokes$args <- k
grid::popViewport()

# Legend keys, in a box of ggplot2's default key size (17.28 pt) by a little
# less, with the settings their layers would give them.
key_mm <- c(17.28, 14) * 25.4 / 72.27
manifest$key_mm <- key_mm
grid::pushViewport(grid::viewport(width = grid::unit(key_mm[[1]], "mm"), height = grid::unit(key_mm[[2]], "mm")))
paint <- paint_settings(seed = 5, dpi = 300)
save_children("key_fill", grid::makeContent(draw_key_watercolor(
  data.frame(fill = "#6A8F4E", alpha = 0.6), list(paint = paint), NULL
)))
save_children("key_point", grid::makeContent(draw_key_point_watercolor(
  data.frame(colour = "#B9794F", alpha = 0.55, size = 5),
  list(paint = point_paint_settings(seed = 6, dpi = 300)), NULL
)))
key_smooth <- draw_key_smooth_watercolor(
  data.frame(colour = "#4E9DB5", fill = NA, alpha = 0.3, linewidth = 1.2),
  list(
    paint = paint_settings(
      pooling = 0.25, pooling_size = 12, rim = 0.1, rim_width = 0.5,
      wobble = 0.25, wobble_size = 2.5, seed = 7, dpi = 300
    ),
    stroke_alpha = 0.7, se = TRUE
  ),
  NULL
)
# The band's key, then the stroke's.
for (i in 1:2) {
  save_children(sprintf("key_smooth_%d", i), grid::makeContent(key_smooth$children[[i]]))
}
save_children("key_line", grid::makeContent(draw_key_line_watercolor(
  data.frame(colour = "#4E9DB5", alpha = 0.7, linewidth = 1.2),
  list(brush = brush_settings(seed = 8, dpi = 300)), NULL
)))
grid::popViewport()
grDevices::dev.off()

# Statistics, as ggplot2's stat_density() and stat_smooth() call R.
set.seed(42)
stat_x <- rgamma(150, 2, 0.5)
stat_y <- 3 + 1.5 * stat_x + rnorm(150, 0, 2)
stat_w <- runif(150, 0.5, 2)
at <- seq(min(stat_x), max(stat_x), length.out = 80)
density_of <- function(w, bw, adjust) {
  stats::density(stat_x, weights = w / sum(w), bw = bw, adjust = adjust,
                 n = 512, from = min(stat_x), to = max(stat_x))$y
}
lm_fit <- stats::predict(stats::lm(stat_y ~ stat_x), data.frame(stat_x = at),
                         se.fit = TRUE, level = 0.9, interval = "confidence")$fit
lo <- stats::loess(stat_y ~ stat_x, span = 0.6)
lo_fit <- stats::predict(lo, data.frame(stat_x = at), se = TRUE)
lo_ci <- lo_fit$se.fit * stats::qt(0.95 / 2 + 0.5, lo_fit$df)
manifest$stats <- list(
  x = stat_x, y = stat_y, w = stat_w, at = at,
  bw_nrd0 = stats::bw.nrd0(stat_x), bw_nrd = stats::bw.nrd(stat_x),
  # A tie-heavy sample, whose IQR is 0.
  ties = c(rep(2, 20), 3, 7), bw_ties = stats::bw.nrd0(c(rep(2, 20), 3, 7)),
  density = density_of(rep(1, 150), "nrd0", 1),
  density_weighted = density_of(stat_w, "nrd", 0.5),
  lm = list(level = 0.9, fit = lm_fit[, "fit"], lwr = lm_fit[, "lwr"], upr = lm_fit[, "upr"]),
  loess = list(span = 0.6, level = 0.95, fit = lo_fit$fit, lwr = lo_fit$fit - lo_ci, upr = lo_fit$fit + lo_ci)
)

# loess past 500 points, where R still computes the trace exactly, and on
# ties, where it warns and carries on.
set.seed(7)
big_x <- stats::runif(600, 0, 10)
big_y <- sin(big_x) + stats::rnorm(600, 0, 0.3)
big_at <- seq(min(big_x), max(big_x), length.out = 80)
big_fit <- stats::predict(stats::loess(big_y ~ big_x), data.frame(big_x = big_at), se = TRUE)
big_ci <- big_fit$se.fit * stats::qt(0.95 / 2 + 0.5, big_fit$df)
ties_x <- c(1, 1, 1, 2, 2, 2, 3, 3, 3, 4)
ties_y <- sin(ties_x) + (0:9) / 10
ties_at <- seq(1, 4, length.out = 80)
ties_fit <- suppressWarnings(
  stats::predict(stats::loess(ties_y ~ ties_x), data.frame(ties_x = ties_at))
)
manifest$stats$loess_big <- list(
  x = big_x, y = big_y, at = big_at, fit = big_fit$fit,
  lwr = big_fit$fit - big_ci, upr = big_fit$fit + big_ci
)
manifest$stats$loess_ties <- list(x = ties_x, y = ties_y, at = ties_at, fit = ties_fit)

# Areas and bars as ggplot2 stacks them: areas that cross 0, one with a
# missing value, one narrower with two values at one position; bars at
# shared positions, and counted bars, whose width counts 0 as a position.
areas <- data.frame(
  x = c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 2, 3, 3, 4),
  y = c(1, 3, -2, 2, 1, 2, NA, 1, 3, 2, 1, 2, 4, 1),
  g = rep(c("a", "b", "c"), c(5, 5, 4))
)
stacked <- suppressWarnings(ggplot2::layer_data(
  ggplot2::ggplot(areas, ggplot2::aes(x, y, fill = g)) + ggplot2::geom_area()
))
manifest$areas <- lapply(1:3, \(i) {
  given <- areas[areas$g == c("a", "b", "c")[[i]] & !is.na(areas$y), ]
  got <- stacked[stacked$group == i, ]
  list(x = given$x, y = given$y, at = got$x, ymin = got$ymin, ymax = got$ymax)
})
bars <- data.frame(x = c(1, 1, 2, 1, 1), y = c(2, -1, 3, 1, -2))
stacked <- ggplot2::layer_data(ggplot2::ggplot(bars, ggplot2::aes(x, y)) + ggplot2::geom_col())
counted <- ggplot2::layer_data(
  ggplot2::ggplot(data.frame(x = c(0.5, 3, 3, 4.5)), ggplot2::aes(x)) + ggplot2::geom_bar()
)
manifest$bars <- list(
  x = bars$x, y = bars$y, xmin = stacked$xmin, xmax = stacked$xmax,
  ymin = stacked$ymin, ymax = stacked$ymax,
  counted = list(
    x = c(0.5, 3, 3, 4.5), at = counted$x, count = counted$count,
    xmin = counted$xmin, xmax = counted$xmax
  )
)

manifest$versions <- list(
  R = R.version.string,
  ambient = as.character(packageVersion("ambient")),
  terra = as.character(packageVersion("terra")),
  sf = as.character(packageVersion("sf")),
  ggplot2 = as.character(packageVersion("ggplot2"))
)
jsonlite::write_json(manifest, file.path(out, "manifest.json"), auto_unbox = TRUE, digits = I(17), pretty = TRUE)
