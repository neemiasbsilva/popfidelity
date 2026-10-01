random_cells <- function(seed, count = 20L, options = 4L, counts = FALSE) {
  set.seed(seed)
  draws <- matrix(stats::rgamma(count * options, shape = 1), nrow = count)
  shares <- draws / rowSums(draws)
  dimnames(shares) <- list(sprintf("cell%02d", seq_len(count) - 1L), paste0("o", seq_len(options) - 1L))
  weights <- if (counts) as.double(sample(20:89, count, replace = TRUE)) else NULL
  cells_from_matrix(shares, counts = weights, question = "q")
}

write_spec <- function(lines) {
  path <- tempfile(fileext = ".yaml")
  writeLines(lines, path)
  path
}
