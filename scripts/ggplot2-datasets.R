# Export ggplot2's mpg and economics datasets as CSV.
#
# Usage: Rscript scripts/ggplot2-datasets.R python/aquarelle/data
#
# Needs R >= 4.3 with ggplot2.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
for (name in c("mpg", "economics")) {
  data <- as.data.frame(getExportedValue("ggplot2", name))
  if (name == "economics") data$date <- format(data$date, "%Y-%m-%d")
  write.csv(data, file.path(args[[1]], paste0(name, ".csv")), row.names = FALSE, quote = FALSE)
}
