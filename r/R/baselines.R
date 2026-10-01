baseline_prediction <- function(survey, kind, seed = 0) {
  check_cells(survey, "survey")
  shares <- rs_baseline(
    kind, as.double(survey$shares), length(survey$labels), length(survey$options), as.double(seed)
  )
  new_cells(
    survey$labels, survey$options,
    matrix(shares, nrow = length(survey$labels)), NULL, survey$question
  )
}

#' Every cell predicted by the equal-weight survey centre: perfect centre, no variation, PFS 0
#'
#' @param survey Cells of the survey.
#' @return Cells.
#' @export
baseline_survey_center <- function(survey) {
  baseline_prediction(survey, "survey_center")
}

#' Every cell predicted by the mean of the other cells
#'
#' @inheritParams baseline_survey_center
#' @return Cells.
#' @export
baseline_leave_one_out <- function(survey) {
  baseline_prediction(survey, "leave_one_out")
}

#' Every cell predicted by the uniform distribution
#'
#' @inheritParams baseline_survey_center
#' @return Cells.
#' @export
baseline_uniform <- function(survey) {
  baseline_prediction(survey, "uniform")
}

#' Every cell predicted by all mass on its own modal answer (Meister et al., 2025)
#'
#' @inheritParams baseline_survey_center
#' @return Cells.
#' @export
baseline_majority <- function(survey) {
  baseline_prediction(survey, "majority")
}

#' The survey distributions shuffled across cells, breaking which cell holds which answers
#'
#' @inheritParams baseline_survey_center
#' @param seed Random seed.
#' @return Cells.
#' @export
baseline_permute_cells <- function(survey, seed = 0) {
  baseline_prediction(survey, "permute_cells", seed)
}

#' (score - null) / (1 - null): zero at the null, one at perfect agreement
#'
#' @param score A score.
#' @param null The score of a null prediction.
#' @return A number.
#' @export
baseline_above_null <- function(score, null) {
  nan_to_na(rs_above_null(as.double(score), as.double(null)))
}

#' The population-level scores of every null prediction of the survey
#'
#' @inheritParams baseline_survey_center
#' @param variant A specification from [pfs_variant()].
#' @param seed Random seed of the permutation.
#' @return A tibble with one row per baseline.
#' @export
baseline_null_scores <- function(survey, variant = pfs_variant(), seed = 0) {
  predictions <- list(
    survey_center = baseline_survey_center(survey),
    uniform = baseline_uniform(survey),
    majority = baseline_majority(survey),
    permute_cells = baseline_permute_cells(survey, seed)
  )
  if (length(survey$labels) >= 2L) {
    predictions$leave_one_out <- baseline_leave_one_out(survey)
  }
  frames <- lapply(names(predictions), function(name) {
    pfs_score_groups(survey, predictions[[name]], variant = variant, identity = list(baseline = name))
  })
  frame <- do.call(rbind, frames)
  frame[, setdiff(names(frame), c("group", "level"))]
}
