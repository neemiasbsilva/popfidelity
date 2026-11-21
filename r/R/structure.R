QUALITY_BANDS <- c("very good", "good", "mediocre", "bad", "very bad")

#' Mantel test of two condensed distance matrices on the same cells, permuting cells (Mantel, 1967)
#'
#' @param first,second Condensed distance vectors over the same cells.
#' @param method `"spearman"`, `"pearson"` or `"kendall"`.
#' @param permutations Number of permutations.
#' @param alternative `"greater"`, `"less"` or `"two-sided"`.
#' @param seed Random seed.
#' @param threads Worker threads, or `NULL`.
#' @return A list with `statistic`, `p_value`, `permutations`, `null_mean` and `null_sd`.
#' @export
structure_mantel <- function(first, second, method = "spearman", permutations = 999L,
                             alternative = "greater", seed = 0, threads = NULL) {
  values <- nan_to_na(rs_mantel(
    as.double(first), as.double(second), method, as.integer(permutations), alternative,
    as.double(seed), resolve_threads(threads)
  ))
  list(
    statistic = values[[1L]],
    p_value = values[[2L]],
    permutations = as.integer(values[[3L]]),
    null_mean = values[[4L]],
    null_sd = values[[5L]]
  )
}

#' The pairwise-distance correlation of PFS structure with a Mantel permutation p-value instead of the naive t test
#'
#' @inheritParams structure_mantel
#' @param survey,model Cells of the survey and of the model.
#' @return A list as [structure_mantel()] returns.
#' @export
structure_test <- function(survey, model, method = "spearman", permutations = 999L,
                           alternative = "greater", seed = 0, threads = NULL) {
  aligned <- cells_align(survey, model)
  structure_mantel(
    metric_pairwise(aligned[[1L]]), metric_pairwise(aligned[[2L]]),
    method = method, permutations = permutations, alternative = alternative,
    seed = seed, threads = threads
  )
}

#' A correlation and its two-sided t-test p-value; Kendall's tau-b has no p-value here
#'
#' @param first,second Numeric vectors.
#' @param method `"spearman"`, `"pearson"` or `"kendall"`.
#' @return A list with `statistic` and `p_value`.
#' @export
structure_correlation <- function(first, second, method = "spearman") {
  values <- nan_to_na(rs_correlation(method, as.double(first), as.double(second)))
  list(statistic = values[[1L]], p_value = values[[2L]])
}

#' Boelaert et al.'s labels for cell errors, right-closed at 0.05, 0.10, 0.15 and 0.30
#'
#' @param errors Cell errors.
#' @return A character vector.
#' @export
structure_quality_bands <- function(errors) {
  rs_quality_bands(as.double(errors))
}

#' Percentage of cells in each quality band, the Machine Bias summary
#'
#' @param survey,model Cells of the survey and of the model.
#' @return A tibble with `quality_band` and `percent`.
#' @export
structure_quality_table <- function(survey, model) {
  errors <- pfs_score_cells(survey, model)$nemd
  labels <- structure_quality_bands(errors)
  counts <- vapply(QUALITY_BANDS, function(band) sum(labels == band), integer(1))
  tibble::tibble(
    quality_band = QUALITY_BANDS,
    percent = 100 * unname(counts) / max(length(labels), 1L)
  )
}
