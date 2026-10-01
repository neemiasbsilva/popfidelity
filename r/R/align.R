#' OpinionQA alignment per row: 1 - W1 / (N - 1) on the ordinal scale (Santurkar et al., 2023)
#'
#' @param human,model Distributions: cells, a matrix with one row per distribution, or a vector.
#' @param positions Option positions, or `NULL` for 0, 1, 2, ...
#' @return A numeric vector.
#' @export
align_opinionqa_alignment <- function(human, model, positions = NULL) {
  reference <- as_distributions(human)
  1 - metric_distance(
    reference, model, "normalised_wasserstein",
    positions = span_positions(ncol(reference), positions)
  )
}

#' OpinionQA representativeness: alignment averaged over questions
#'
#' @param pairs A list with one `list(human, model)` or `list(human, model, positions)` per question.
#' @return A number.
#' @export
align_opinionqa_representativeness <- function(pairs) {
  mean(vapply(pairs, function(pair) {
    mean(align_opinionqa_alignment(pair[[1L]], pair[[2L]], if (length(pair) > 2L) pair[[3L]] else NULL))
  }, numeric(1)))
}

#' OpinionQA steerability: per question the best alignment over steering prompts, then the mean
#'
#' @param human A list with one human distribution per question.
#' @param steered A list with one matrix per question, one row per steering prompt.
#' @param positions A list of option positions per question, or `NULL`.
#' @return A number.
#' @export
align_opinionqa_steerability <- function(human, steered, positions = NULL) {
  if (length(human) != length(steered)) {
    stop_spec("one steered matrix per human distribution")
  }
  mean(vapply(seq_along(human), function(index) {
    target <- as.double(human[[index]])
    candidates <- as_distributions(steered[[index]])
    spots <- span_positions(length(target), if (is.null(positions)) NULL else positions[[index]])
    rs_steerability(target, as.double(candidates), nrow(candidates), spots)
  }, numeric(1)))
}

#' OpinionQA consistency from a topics-by-groups alignment table: the best group and how often it wins
#'
#' @param alignment A data frame or matrix, one row per topic, one column per group.
#' @return A list with `group` and `share`.
#' @export
align_opinionqa_consistency <- function(alignment) {
  table <- as.matrix(alignment)
  storage.mode(table) <- "double"
  result <- rs_consistency(as.double(table), nrow(table), ncol(table))
  list(group = colnames(table)[[result[[1L]] + 1L]], share = result[[2L]])
}

#' GlobalOpinionQA similarity per row: 1 - JS distance (Durmus et al., 2024); the log base is a choice
#'
#' @inheritParams align_opinionqa_alignment
#' @param base Logarithm base of the Jensen-Shannon distance.
#' @return A numeric vector.
#' @export
align_globalopinionqa_similarity <- function(human, model, base = 2) {
  1 - metric_distance(human, model, "js_distance", base = base)
}

#' Mean total variation over groups and questions with uniform and majority baselines (Meister et al., 2025)
#'
#' @inheritParams align_opinionqa_alignment
#' @return A list with `total_variation`, `uniform_baseline` and `majority_baseline`.
#' @export
align_meister <- function(human, model) {
  reference <- as_distributions(human)
  rows <- nrow(reference)
  width <- ncol(reference)
  list(
    total_variation = mean(metric_distance(reference, model, "total_variation")),
    uniform_baseline = mean(rs_reference_baseline("uniform", as.double(reference), rows, width)),
    majority_baseline = mean(rs_reference_baseline("majority", as.double(reference), rows, width))
  )
}

#' SimBench score 100 (1 - TVD / TVD_uniform) against the dataset-mean uniform distance (Hu et al., 2026)
#'
#' @inheritParams align_opinionqa_alignment
#' @param per_item Divide item by item instead of by the dataset means.
#' @return A number.
#' @export
align_simbench <- function(human, model, per_item = FALSE) {
  reference <- as_distributions(human)
  model_tvd <- metric_distance(reference, model, "total_variation")
  uniform_tvd <- rs_reference_baseline("uniform", as.double(reference), nrow(reference), ncol(reference))
  rs_simbench_score(as.double(model_tvd), as.double(uniform_tvd), isTRUE(per_item))
}

#' SubPOP's unnormalised Wasserstein distance per row (Suh et al., 2025)
#'
#' @inheritParams align_opinionqa_alignment
#' @return A numeric vector.
#' @export
align_subpop_distance <- function(human, model) {
  metric_distance(human, model, "emd")
}

#' Mean distance between a human distribution and its multinomial resamples, SubPOP's lower bound
#'
#' @param human One human distribution.
#' @param respondents Respondents per resample.
#' @param draws Number of resamples.
#' @param seed Random seed.
#' @return A number.
#' @export
align_subpop_noise_floor <- function(human, respondents, draws = 1000L, seed = 0) {
  rs_resampling_floor(as.double(human), as.integer(respondents), as.integer(draws), as.double(seed))
}

#' Share of the gap from a zero-shot distance to the human noise floor that a model closes
#'
#' @param model,zero_shot,floor Distances of the model, of the zero-shot model and of the noise floor.
#' @return A number.
#' @export
align_relative_improvement <- function(model, zero_shot, floor) {
  gap <- zero_shot - floor
  if (gap == 0) NA_real_ else (zero_shot - model) / gap
}

#' Share of questions whose distance is within each threshold (Zhao et al., 2024)
#'
#' @param distances One distance per question.
#' @param thresholds Thresholds, or `NULL` for 0 to 1 by 0.05.
#' @return A tibble with `threshold` and `share_within`.
#' @export
align_threshold_curve <- function(distances, thresholds = NULL) {
  points <- if (is.null(thresholds)) round(seq(0, 1, by = 0.05), 2) else as.double(thresholds)
  tibble::tibble(
    threshold = points,
    share_within = rs_threshold_curve(as.double(distances), points)
  )
}

#' A-bias |P(label A) - 1/k| of answers under randomised option order (Dominguez-Olmedo et al., 2024)
#'
#' @param label_shares Share of answers per option label, label A first.
#' @return A number.
#' @export
align_a_bias <- function(label_shares) {
  shares <- as.double(label_shares)
  abs(shares[[1L]] - 1 / length(shares))
}
