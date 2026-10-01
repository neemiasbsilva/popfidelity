as_table_matrix <- function(values) {
  table <- as.matrix(values)
  if (length(dim(table)) != 2L) {
    stop_spec("expected a two-dimensional table")
  }
  storage.mode(table) <- "double"
  table
}

#' Intraclass correlation of a subjects-by-runs table (Shrout and Fleiss, 1979; McGraw and Wong, 1996)
#'
#' @param ratings A table with one row per subject and one column per run or rater.
#' @param model `"oneway"`, `"consistency"` or `"agreement"`.
#' @param average Reliability of the average of the columns instead of a single one.
#' @return A number.
#' @export
reliability_icc <- function(ratings, model = "agreement", average = FALSE) {
  table <- as_table_matrix(ratings)
  nan_to_na(rs_icc(as.double(table), nrow(table), ncol(table), model, isTRUE(average)))
}

#' Cronbach's alpha of a respondents-by-items table (Cronbach, 1951)
#'
#' @param scores A table with one row per respondent and one column per item.
#' @return A number.
#' @export
reliability_cronbach_alpha <- function(scores) {
  table <- as_table_matrix(scores)
  nan_to_na(rs_cronbach_alpha(as.double(table), nrow(table), ncol(table)))
}

#' Reliability of a measure `factor` times as long (Spearman, 1910; Brown, 1910)
#'
#' @param reliability Reliability of the current length.
#' @param factor Length multiplier.
#' @return A number.
#' @export
reliability_spearman_brown <- function(reliability, factor = 2) {
  rs_spearman_brown(as.double(reliability), as.double(factor))
}

#' Krippendorff's alpha of a units-by-coders table with NA for missing codes (Krippendorff, 1970)
#'
#' @param data A table with one row per unit and one column per coder.
#' @param level `"nominal"`, `"ordinal"`, `"interval"` or `"ratio"`.
#' @return A number.
#' @export
reliability_krippendorff_alpha <- function(data, level = "ordinal") {
  table <- as_table_matrix(data)
  nan_to_na(rs_krippendorff_alpha(as.double(table), nrow(table), ncol(table), level))
}

#' Fleiss' kappa from a subjects-by-categories table of rater counts (Fleiss, 1971)
#'
#' @param counts A table with one row per subject and one column per category.
#' @return A number.
#' @export
reliability_fleiss_kappa <- function(counts) {
  table <- as_table_matrix(counts)
  nan_to_na(rs_fleiss_kappa(as.double(table), nrow(table), ncol(table)))
}

#' (sd_seed + sd_prompt) / sd_signal; above one the signal is lost in noise (Nguyen and Ahmad, 2026)
#'
#' @param seed_sd,prompt_sd,signal_sd Standard deviations across seeds, prompts and the signal.
#' @return A number.
#' @export
reliability_noise_to_signal <- function(seed_sd, prompt_sd, signal_sd) {
  nan_to_na(rs_noise_to_signal(as.double(seed_sd), as.double(prompt_sd), as.double(signal_sd)))
}

#' Share of items whose two answer indices differ, such as first-token versus text (Wang et al., 2024)
#'
#' @param first,second Answer indices; `NA` or negative values are skipped.
#' @return A number.
#' @export
reliability_mismatch_rate <- function(first, second) {
  left <- as.integer(first)
  right <- as.integer(second)
  left[is.na(left)] <- -1L
  right[is.na(right)] <- -1L
  nan_to_na(rs_mismatch_rate(left, right))
}

#' Mean and sample SD of repeated run values
#'
#' @param values Run values.
#' @return A list with `mean` and `sd`.
#' @export
reliability_run_spread <- function(values) {
  values <- as.double(values)
  list(mean = mean(values), sd = if (length(values) > 1L) stats::sd(values) else NA_real_)
}
