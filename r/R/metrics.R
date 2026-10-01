#' Names of every distance and divergence the core computes
#'
#' @return A character vector.
#' @export
metric_names <- function() {
  rs_metric_names()
}

#' A distance or divergence between matching rows; one-row inputs broadcast
#'
#' @param reference,compared Distributions: cells, a matrix with one row per distribution, or a vector.
#' @param metric A name from [metric_names()].
#' @param epsilon Smoothing added before Kullback-Leibler, or `NULL`.
#' @param base Logarithm base for KL and Jensen-Shannon, or `NULL` for 2.
#' @param bandwidth Gaussian kernel bandwidth for MMD, or `NULL`.
#' @param positions Option positions on the answer scale, or `NULL` for 0, 1, 2, ...
#' @return A numeric vector with one value per row.
#' @export
#' @examples
#' metric_distance(c(0.2, 0.8), c(0.5, 0.5), "total_variation")
metric_distance <- function(reference, compared, metric = "nemd", epsilon = NULL, base = NULL,
                            bandwidth = NULL, positions = NULL) {
  reference <- as_distributions(reference)
  compared <- as_distributions(compared)
  if (ncol(reference) != ncol(compared)) {
    stop_spec("distributions over ", ncol(reference), " and ", ncol(compared), " options")
  }
  nan_to_na(rs_distance(
    metric, as.double(reference), nrow(reference), as.double(compared), nrow(compared),
    ncol(reference), as_number_or_null(epsilon), as_number_or_null(base),
    as_number_or_null(bandwidth), as_number_or_null(positions)
  ))
}

#' The metric between every pair of rows: the condensed vector of `dist()` or the square matrix
#'
#' @inheritParams metric_distance
#' @param cells Cells or a matrix with one distribution per row.
#' @param form `"condensed"` or `"square"`.
#' @return A numeric vector or a symmetric matrix.
#' @export
metric_pairwise <- function(cells, metric = "nemd", form = c("condensed", "square"), epsilon = NULL,
                            base = NULL, bandwidth = NULL, positions = NULL) {
  form <- match.arg(form)
  shares <- as_distributions(cells)
  values <- nan_to_na(rs_pairwise(
    metric, as.double(shares), nrow(shares), ncol(shares), as_number_or_null(epsilon),
    as_number_or_null(base), as_number_or_null(bandwidth), as_number_or_null(positions)
  ))
  if (form == "condensed") {
    return(values)
  }
  rows <- nrow(shares)
  square <- matrix(0, rows, rows, dimnames = list(rownames(shares), rownames(shares)))
  square[lower.tri(square)] <- values
  square + t(square)
}

rowwise_summary <- function(summary, cells, base = 2) {
  shares <- as_distributions(cells)
  nan_to_na(rs_rowwise_summary(summary, as.double(shares), nrow(shares), ncol(shares), as.double(base)))
}

#' Shannon entropy of each row in the given log base
#'
#' @param cells Cells or a matrix with one distribution per row.
#' @param base Logarithm base.
#' @return A numeric vector.
#' @export
metric_entropy <- function(cells, base = 2) {
  rowwise_summary("entropy", cells, base)
}

#' Entropy of each row over its maximum log K (Dominguez-Olmedo et al., 2024)
#'
#' @inheritParams metric_entropy
#' @return A numeric vector.
#' @export
metric_normalised_entropy <- function(cells) {
  rowwise_summary("normalised_entropy", cells)
}

#' Effective number of options exp(H) of each row (Hill, 1973)
#'
#' @inheritParams metric_entropy
#' @return A numeric vector.
#' @export
metric_effective_categories <- function(cells) {
  rowwise_summary("effective_categories", cells)
}

#' Simpson's collision probability, the sum of squared shares, of each row (Simpson, 1949)
#'
#' @inheritParams metric_entropy
#' @return A numeric vector.
#' @export
metric_collision <- function(cells) {
  rowwise_summary("collision", cells)
}

#' Share of the most common answer in each row (Ozkan, 2026)
#'
#' @inheritParams metric_entropy
#' @return A numeric vector.
#' @export
metric_modal_concentration <- function(cells) {
  rowwise_summary("modal_concentration", cells)
}

#' Every catalogued measure with its family, tier, formula, origin and LLM-application references
#'
#' @return A tibble with one row per measure.
#' @export
metric_registry <- function() {
  tibble::as_tibble(rs_metric_registry())
}

#' Benchmarks whose official scores the catalogue documents
#'
#' @return A tibble with one row per benchmark.
#' @export
metric_benchmarks <- function() {
  tibble::as_tibble(rs_benchmark_registry())
}

#' Version of the compiled core
#'
#' @return A version string.
#' @export
popfidelity_core_version <- function() {
  rs_version()
}
