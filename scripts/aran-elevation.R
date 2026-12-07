# Build the example elevation of the Aran Islands and the Clare coast.
#
# Usage: Rscript scripts/aran-elevation.R DIR python/aquarelle/data
#
# DIR holds two tiles of the Copernicus DEM GLO-90, downloaded from
# https://copernicus-dem-90m.s3.amazonaws.com/:
#   Copernicus_DSM_COG_30_N52_00_W010_00_DEM.tif
#   Copernicus_DSM_COG_30_N53_00_W010_00_DEM.tif
#
# The tiles are merged and cropped, cells that don't touch the land of
# aran.geojson are set missing, so that coastal cliffs keep their heights, and heights are rounded to whole metres.
# The grid is written as gzipped little-endian int16, row by row from the
# north, with -32768 for missing cells; aran-elevation.json records its
# shape, bounds and source. Needs R >= 4.3 with terra, sf and jsonlite.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
tiles <- file.path(args[[1]], sprintf("Copernicus_DSM_COG_30_%s_W010_00_DEM.tif", c("N52_00", "N53_00")))
out <- args[[2]]

dem <- terra::merge(terra::rast(tiles[[1]]), terra::rast(tiles[[2]]))
# The tutorial's extent, in longitude and latitude, with a margin.
dem <- terra::crop(dem, terra::ext(-9.92, -9.21, 52.94, 53.2), snap = "out")
land <- sf::st_read(file.path(out, "aran.geojson"), quiet = TRUE)
dem <- terra::mask(dem, terra::vect(land), touches = TRUE)

heights <- round(terra::as.matrix(dem, wide = TRUE))
heights[is.na(heights)] <- -32768
storage.mode(heights) <- "integer"
con <- gzfile(file.path(out, "aran-elevation.i16.gz"), "wb")
writeBin(as.vector(t(heights)), con, size = 2, endian = "little")
close(con)

e <- as.vector(terra::ext(dem))
jsonlite::write_json(
  list(
    shape = dim(heights),
    bounds = unname(c(e[["xmin"]], e[["ymin"]], e[["xmax"]], e[["ymax"]])),
    crs = "EPSG:4326",
    missing = -32768,
    source = c(
      "Copernicus_DSM_COG_30_N52_00_W010_00_DEM",
      "Copernicus_DSM_COG_30_N53_00_W010_00_DEM"
    )
  ),
  file.path(out, "aran-elevation.json"),
  auto_unbox = TRUE, digits = I(17), pretty = TRUE
)
