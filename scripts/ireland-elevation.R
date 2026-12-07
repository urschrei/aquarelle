# Build the example elevation of the island of Ireland.
#
# Usage: Rscript scripts/ireland-elevation.R DIR python/aquarelle/data
#
# DIR holds the tiles of the Copernicus DEM GLO-90 between 51 and 56 degrees
# north and 5 and 11 degrees west, downloaded from
# https://copernicus-dem-90m.s3.amazonaws.com/ (tiles of open sea don't
# exist), and python/aquarelle/data holds ireland.geojson, made by
# scripts/ireland.py.
#
# The tiles are merged, cropped and averaged over blocks of 10 by 10 cells,
# to 30 by 45 seconds of arc (about 900 m); cells that don't touch the land
# of ireland.geojson are set missing, and heights are rounded to whole
# metres. Written as aran-elevation.R writes the Aran Islands. Needs R >= 4.3
# with terra, sf and jsonlite.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
tiles <- Sys.glob(file.path(args[[1]], "Copernicus_DSM_COG_30_N5[1-5]_00_W01[01]_00_DEM.tif"))
tiles <- c(tiles, Sys.glob(file.path(args[[1]], "Copernicus_DSM_COG_30_N5[1-5]_00_W00[6-9]_00_DEM.tif")))
out <- args[[2]]

dem <- terra::merge(terra::sprc(lapply(tiles, terra::rast)))
dem <- terra::crop(dem, terra::ext(-10.75, -5.35, 51.35, 55.45), snap = "out")
dem <- terra::aggregate(dem, fact = 10, fun = "mean", na.rm = TRUE)
land <- sf::st_read(file.path(out, "ireland.geojson"), quiet = TRUE)
dem <- terra::mask(dem, terra::vect(land), touches = TRUE)

heights <- round(terra::as.matrix(dem, wide = TRUE))
heights[is.na(heights)] <- -32768
storage.mode(heights) <- "integer"
con <- gzfile(file.path(out, "ireland-elevation.i16.gz"), "wb")
writeBin(as.vector(t(heights)), con, size = 2, endian = "little")
close(con)

e <- as.vector(terra::ext(dem))
jsonlite::write_json(
  list(
    shape = dim(heights),
    bounds = unname(c(e[["xmin"]], e[["ymin"]], e[["xmax"]], e[["ymax"]])),
    crs = "EPSG:4326",
    missing = -32768,
    source = sort(sub("\\.tif$", "", basename(tiles)))
  ),
  file.path(out, "ireland-elevation.json"),
  auto_unbox = TRUE, digits = I(17), pretty = TRUE
)
