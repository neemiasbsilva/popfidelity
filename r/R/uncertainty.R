TIE_TOLERANCE <- 1e-12

RESAMPLED_METRICS <- c(
  "e_mean_nemd", "adaptability_ratio", "rho_structure", "rho_orientation", "c_center_nemd",
  "score_accuracy", "score_adaptability", "score_structure", "score_center", "pfs"
)

resampled <- function(kind, survey, model, variant, draws, seed, threads) {
  aligned <- cells_align(survey, model)
  survey <- aligned[[1L]]
  model <- aligned[[2L]]
  chosen <- variant_arguments(list(variant))
  rs_resampled_scores(
    kind, as.double(survey$shares), as.double(model$shares),
    length(survey$labels), length(survey$options), survey$counts,
    chosen$names, chosen$dispersion, chosen$adaptability, chosen$structure,
    chosen$clipped, chosen$aggregate, chosen$weighted, chosen$round_pairs,
    as.integer(draws), as.double(seed), resolve_threads(threads)
  )
}

#' Percentile intervals from resampling cells with replacement; each draw is seeded on its own
#'
#' @param survey,model Cells of the survey and of the model.
#' @param variant A specification from [pfs_variant()].
#' @param draws Number of resamples.
#' @param seed Random seed.
#' @param confidence Interval confidence.
#' @param threads Worker threads, or `NULL`.
#' @return A tibble with `metric`, `estimate`, `ci_low`, `ci_high` and `draws`.
#' @export
uncertainty_bootstrap <- function(survey, model, variant = pfs_variant(), draws = 1000L, seed = 0,
                                  confidence = 0.95, threads = NULL) {
  observed <- pfs_score(survey, model, variant, threads = threads)
  values <- resampled("bootstrap", survey, model, variant, draws, seed, threads)
  tail <- (1 - confidence) / 2
  rows <- lapply(RESAMPLED_METRICS, function(metric) {
    finite <- values[[metric]][is.finite(values[[metric]])]
    bounds <- if (length(finite)) {
      stats::quantile(finite, c(tail, 1 - tail), type = 7L, names = FALSE)
    } else {
      c(NA_real_, NA_real_)
    }
    tibble::tibble(
      metric = metric,
      estimate = observed[[metric]][[1L]],
      ci_low = bounds[[1L]],
      ci_high = bounds[[2L]],
      draws = length(finite)
    )
  })
  do.call(rbind, rows)
}

#' Scores after shuffling model cells: the null of no cell correspondence, with one-sided p-values in which near-ties count as extreme
#'
#' @inheritParams uncertainty_bootstrap
#' @return A tibble with `metric`, `observed`, `null_mean`, `null_sd` and `p_value`.
#' @export
uncertainty_permutation_null <- function(survey, model, variant = pfs_variant(), draws = 999L,
                                         seed = 0, threads = NULL) {
  observed <- pfs_score(survey, model, variant, threads = threads)
  values <- resampled("permutation", survey, model, variant, draws, seed, threads)
  rows <- lapply(RESAMPLED_METRICS, function(metric) {
    null <- values[[metric]][is.finite(values[[metric]])]
    estimate <- observed[[metric]][[1L]]
    greater <- !metric %in% c("e_mean_nemd", "c_center_nemd")
    margin <- TIE_TOLERANCE * max(1, abs(estimate))
    extreme <- if (greater) sum(null >= estimate - margin) else sum(null <= estimate + margin)
    tibble::tibble(
      metric = metric,
      observed = estimate,
      null_mean = if (length(null)) mean(null) else NA_real_,
      null_sd = if (length(null) > 1L) stats::sd(null) else NA_real_,
      p_value = if (is.na(estimate)) NA_real_ else (extreme + 1) / (length(null) + 1)
    )
  })
  do.call(rbind, rows)
}

#' Half-widths of t intervals from one deviation pooled over conditions by degrees of freedom
#'
#' @param deviations Run-to-run standard deviations, one per condition.
#' @param runs Runs per condition.
#' @param confidence Interval confidence.
#' @return A numeric vector.
#' @export
uncertainty_pooled_t_interval <- function(deviations, runs, confidence = 0.95) {
  nan_to_na(rs_pooled_t_interval(as.double(deviations), as.double(runs), as.double(confidence)))
}

#' Mean of a few run values and the half-width t(1 - a/2, n - 1) s / sqrt(n)
#'
#' @param values Run values.
#' @param confidence Interval confidence.
#' @return A list with `mean` and `half_width`.
#' @export
uncertainty_mean_interval <- function(values, confidence = 0.95) {
  result <- nan_to_na(rs_mean_interval(as.double(values), as.double(confidence)))
  list(mean = result[[1L]], half_width = result[[2L]])
}

#' Quantile of Student's t distribution, computed in the core so Python and R agree
#'
#' @param probability Lower-tail probability.
#' @param freedom Degrees of freedom.
#' @return A number.
#' @export
uncertainty_t_quantile <- function(probability, freedom) {
  rs_student_t_ppf(as.double(probability), as.double(freedom))
}
