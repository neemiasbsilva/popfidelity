pooled_shares <- function(shares, counts) {
  if (is.null(counts)) {
    return(colMeans(shares))
  }
  colSums(shares * (counts / sum(counts)))
}

cell_positions <- function(cells, positions) {
  span_positions(length(cells$options), positions)
}

aligned_pair <- function(survey, model) {
  aligned <- cells_align(survey, model)
  list(survey = aligned[[1L]], model = aligned[[2L]])
}

#' Model answer SD over survey answer SD, pooled or averaged within cells (Bisbee et al., 2024)
#'
#' @param survey,model Cells of the survey and of the model.
#' @param positions Option positions, or `NULL` for 0, 1, 2, ...
#' @param within Average the ratio within cells instead of pooling.
#' @return A number.
#' @export
dispersion_sd_ratio <- function(survey, model, positions = NULL, within = FALSE) {
  pair <- aligned_pair(survey, model)
  spots <- cell_positions(pair$survey, positions)
  if (within) {
    return(mean(metric_distance(pair$survey, pair$model, "sd_ratio", positions = spots)))
  }
  pooled_survey <- pooled_shares(pair$survey$shares, pair$survey$counts)
  pooled_model <- pooled_shares(pair$model$shares, pair$survey$counts)
  metric_distance(pooled_survey, pooled_model, "sd_ratio", positions = spots)[[1L]]
}

#' Answer variance over the squared scale range, per cell (Williams et al., 2026)
#'
#' @param cells Cells.
#' @param positions Option positions, or `NULL` for 0, 1, 2, ...
#' @return A numeric vector.
#' @export
dispersion_normalised_variance <- function(cells, positions = NULL) {
  check_cells(cells)
  nan_to_na(rs_normalised_variance(
    as.double(cells$shares), length(cells$labels), length(cells$options),
    cell_positions(cells, positions)
  ))
}

level_means <- function(cells, facets, family) {
  if (inherits(facets, "popfidelity_facet_spec")) {
    facets <- facets_from_labels(facets, cells$labels)
  }
  known <- facets_for_cells(facets, cells$labels)
  chosen <- Filter(function(item) identical(item$name, family), known$families)
  if (!length(chosen)) {
    stop_spec("no facet family '", family, "'")
  }
  chosen <- chosen[[1L]]
  rows <- list()
  for (level in chosen$levels) {
    mask <- !is.na(chosen$assignment) & chosen$assignment == level
    if (any(mask)) {
      rows[[level]] <- colMeans(cells$shares[mask, , drop = FALSE])
    }
  }
  do.call(rbind, rows)
}

#' Model between-level gap in the share answering at or above an option over the survey gap (Chen et al., 2026)
#'
#' @inheritParams dispersion_sd_ratio
#' @param facets Facets or a facets spec.
#' @param family Demographic family.
#' @param from_option Position of the first option counted, starting at 1.
#' @return A list with `survey_gap`, `model_gap` and `gap_inflation`.
#' @export
dispersion_gap_inflation <- function(survey, model, facets, family, from_option) {
  pair <- aligned_pair(survey, model)
  survey_levels <- level_means(pair$survey, facets, family)
  model_levels <- level_means(pair$model, facets, family)
  from_option <- as.integer(from_option)
  if (from_option < 1L || from_option > ncol(survey_levels)) {
    stop_spec("from_option must lie between 1 and ", ncol(survey_levels))
  }
  values <- nan_to_na(rs_gap_inflation(
    as.double(survey_levels), as.double(model_levels), nrow(survey_levels),
    ncol(survey_levels), from_option - 1L
  ))
  list(survey_gap = values[[1L]], model_gap = values[[2L]], gap_inflation = values[[3L]])
}

#' Entropy, effective-category and collision ratios of the pooled model over the pooled survey answers
#'
#' @inheritParams dispersion_sd_ratio
#' @return A list with `entropy_ratio`, `effective_categories_ratio` and `collision_ratio`.
#' @export
dispersion_diversity_ratios <- function(survey, model) {
  pair <- aligned_pair(survey, model)
  pooled_survey <- pooled_shares(pair$survey$shares, pair$survey$counts)
  pooled_model <- pooled_shares(pair$model$shares, pair$survey$counts)
  list(
    entropy_ratio = metric_entropy(pooled_model) / metric_entropy(pooled_survey),
    effective_categories_ratio = metric_effective_categories(pooled_model) /
      metric_effective_categories(pooled_survey),
    collision_ratio = sum(pooled_model^2) / sum(pooled_survey^2)
  )
}

#' Per cell, options the model never gives and the survey share on them (Doudkin, 2026)
#'
#' @inheritParams dispersion_sd_ratio
#' @param threshold Largest model share counted as never given.
#' @return A tibble with `cell_id`, `collapsed_options` and `unexpressed_prevalence`.
#' @export
dispersion_support_collapse <- function(survey, model, threshold = 0) {
  pair <- aligned_pair(survey, model)
  table <- rs_support_collapse(
    as.double(pair$survey$shares), as.double(pair$model$shares),
    length(pair$survey$labels), length(pair$survey$options), as.double(threshold)
  )
  tibble::tibble(
    cell_id = pair$survey$labels,
    collapsed_options = as.integer(table$collapsed_options),
    unexpressed_prevalence = table$unexpressed_prevalence
  )
}

#' Per cell, modal concentration of each side and whether the model exceeds the survey by `margin` (Ozkan, 2026)
#'
#' @inheritParams dispersion_sd_ratio
#' @param margin Excess concentration that counts as collapse.
#' @return A tibble with one row per common cell.
#' @export
dispersion_modal_collapse <- function(survey, model, margin = 0.15) {
  pair <- aligned_pair(survey, model)
  survey_mode <- metric_modal_concentration(pair$survey)
  model_mode <- metric_modal_concentration(pair$model)
  tibble::tibble(
    cell_id = pair$survey$labels,
    survey_concentration = survey_mode,
    model_concentration = model_mode,
    collapsed = model_mode - survey_mode > margin
  )
}

#' Between-cell variance shares and Cramer's V, model minus survey (Chen et al., 2026); needs counts
#'
#' @inheritParams dispersion_sd_ratio
#' @return A named list of the survey and model values and their differences.
#' @export
dispersion_stereotyping <- function(survey, model, positions = NULL) {
  pair <- aligned_pair(survey, model)
  if (is.null(pair$survey$counts) || is.null(pair$model$counts)) {
    stop_spec("both sides need answer counts per cell")
  }
  spots <- cell_positions(pair$survey, positions)
  eta <- function(cells) {
    rs_eta_squared(
      as.double(cells$shares), length(cells$labels), length(cells$options),
      as.double(cells$counts), spots
    )
  }
  cramers_v <- function(cells) {
    rs_association(
      as.double(cells$shares), length(cells$labels), length(cells$options),
      as.double(cells$counts)
    )[[3L]]
  }
  eta_survey <- eta(pair$survey)
  eta_model <- eta(pair$model)
  v_survey <- cramers_v(pair$survey)
  v_model <- cramers_v(pair$model)
  lapply(list(
    eta_squared_survey = eta_survey,
    eta_squared_model = eta_model,
    delta_eta_squared = eta_model - eta_survey,
    cramers_v_survey = v_survey,
    cramers_v_model = v_model,
    delta_cramers_v = v_model - v_survey
  ), nan_to_na)
}

#' Pearson's chi-square test of independence between cells and answers, with Cramer's V
#'
#' @param cells Cells with respondent counts.
#' @return A list with `chi_square`, `p_value` and `cramers_v`.
#' @export
dispersion_association <- function(cells) {
  check_cells(cells)
  if (is.null(cells$counts)) {
    stop_spec("the cells need answer counts")
  }
  values <- nan_to_na(rs_association(
    as.double(cells$shares), length(cells$labels), length(cells$options), as.double(cells$counts)
  ))
  list(chi_square = values[[1L]], p_value = values[[2L]], cramers_v = values[[3L]])
}
