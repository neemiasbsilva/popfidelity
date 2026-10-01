MIN_VALID_ANSWERS <- 20L

cells_from_rows <- function(cells, rows, weights, question) {
  valid <- stats::complete.cases(rows)
  labels <- as.character(cells)[valid]
  values <- rows[valid, , drop = FALSE]
  if (!nrow(values)) {
    empty <- matrix(numeric(), nrow = 0L, ncol = length(question$labels))
    return(new_cells(character(), question$labels, empty, numeric(), question$id))
  }
  weight <- if (is.null(weights)) rep(1, nrow(values)) else as.double(weights)[valid]
  ordered <- radix_sort(unique(labels))
  group <- factor(labels, levels = ordered)
  totals <- rowsum(values * weight, group, reorder = TRUE)
  weight_totals <- rowsum(weight, group, reorder = TRUE)[, 1L]
  counts <- as.double(table(group))
  new_cells(ordered, question$labels, totals / weight_totals, counts, question$id)
}

one_hot <- function(indices, options) {
  rows <- matrix(NA_real_, nrow = length(indices), ncol = options)
  answered <- which(!is.na(indices))
  rows[answered, ] <- 0
  rows[cbind(answered, indices[answered])] <- 1
  rows
}

check_question <- function(question) {
  if (!inherits(question, "popfidelity_question")) {
    stop_spec("`question` must come from read_questions()")
  }
  invisible(question)
}

#' Each cell's survey answer shares: one-hot answers in option order, averaged over valid answers
#'
#' @param respondents A data frame with one row per respondent.
#' @param question A question from [read_questions()].
#' @param cell Cell label column.
#' @param answer Answer column, or `NULL` for the question id.
#' @param weight Survey weight column, or `NULL`.
#' @return Cells with the number of valid answers per cell as counts.
#' @export
aggregate_survey <- function(respondents, question, cell = "cell_id", answer = NULL, weight = NULL) {
  check_question(question)
  column <- answer %||% question$id
  for (required in c(cell, column)) {
    if (!required %in% names(respondents)) {
      stop_spec("respondents have no '", required, "' column")
    }
  }
  indices <- question_label_index(question, respondents[[column]])
  weights <- if (is.null(weight)) NULL else respondents[[weight]]
  cells_from_rows(respondents[[cell]], one_hot(indices, length(question$labels)), weights, question)
}

#' Each cell's full-answer shares: parsed answers joined to respondents, averaged over valid answers
#'
#' @inheritParams aggregate_survey
#' @param answers A data frame with one parsed answer per respondent.
#' @param respondent Respondent id column in both tables.
#' @return Cells.
#' @export
aggregate_fa <- function(answers, respondents, question, cell = "cell_id", respondent = "respondent_id",
                         answer = "answer") {
  check_question(question)
  ids <- as.character(answers[[respondent]])
  if (anyDuplicated(ids)) {
    stop_spec("a respondent has more than one full answer")
  }
  matched <- answers[[answer]][match(as.character(respondents[[respondent]]), ids)]
  text <- question_normalise(question, matched)
  indices <- question_canonical_index(question, text)
  unknown <- !is.na(text) & is.na(indices)
  if (any(unknown)) {
    stop_spec(question$id, ": '", text[unknown][[1L]], "' is not a canonical answer")
  }
  cells_from_rows(respondents[[cell]], one_hot(indices, length(question$labels)), NULL, question)
}

#' Each cell's next-token shares: every respondent takes its profile's distribution, averaged per cell
#'
#' @inheritParams aggregate_survey
#' @param profiles A data frame with one next-token distribution per profile.
#' @param profile Profile id column in both tables.
#' @param columns Share columns in option order, or `NULL` for the option labels.
#' @return Cells.
#' @export
aggregate_ntp <- function(profiles, respondents, question, cell = "cell_id", profile = "profile_id",
                          columns = NULL) {
  check_question(question)
  names <- columns %||% question$labels
  ids <- as.character(profiles[[profile]])
  if (anyDuplicated(ids)) {
    stop_spec("a profile has more than one next-token distribution")
  }
  table <- as.matrix(as.data.frame(profiles)[names])
  storage.mode(table) <- "double"
  matched <- table[match(as.character(respondents[[profile]]), ids), , drop = FALSE]
  cells_from_rows(respondents[[cell]], matched, NULL, question)
}

#' Cells from elicited records: full answers per respondent, or next-token shares per profile
#'
#' @inheritParams aggregate_survey
#' @param records Records from [read_records()].
#' @param mode `"fa"` or `"ntp"`.
#' @param respondent Respondent id column of `respondents`.
#' @param profile Profile id column of `respondents`.
#' @return Cells.
#' @export
aggregate_records <- function(records, respondents, question, mode, cell = "cell_id",
                              respondent = "respondent_id", profile = "profile_id") {
  check_question(question)
  chosen <- records[
    as.character(records$question) == question$id &
      as.character(records$mode) == mode &
      as.character(records$status) %in% "ok", ,
    drop = FALSE
  ]
  if (mode == "fa") {
    answers <- data.frame(as.character(chosen$prompt_id), stringsAsFactors = FALSE)
    names(answers) <- respondent
    answers$answer <- as.character(chosen$answer)
    return(aggregate_fa(answers, respondents, question, cell = cell, respondent = respondent))
  }
  ordered <- lapply(chosen$shares, function(values) {
    if (is.null(names(values))) as.double(values) else unname(values[question$labels])
  })
  shares <- do.call(rbind, ordered)
  if (is.null(shares)) {
    shares <- matrix(numeric(), nrow = 0L, ncol = length(question$labels))
  }
  colnames(shares) <- question$labels
  profiles <- as.data.frame(shares, check.names = FALSE)
  profiles[[profile]] <- as.character(chosen$prompt_id)
  aggregate_ntp(profiles, respondents, question, cell = cell, profile = profile)
}

#' The cells kept for scoring: present in the survey and with `min_valid` valid answers in every model
#'
#' @param survey Cells of the survey.
#' @param models A named list of model cells with answer counts.
#' @param min_valid Fewest valid model answers a cell needs.
#' @return A list with `survey` and `models` restricted to the kept cells.
#' @export
retain_cells <- function(survey, models, min_valid = MIN_VALID_ANSWERS) {
  check_cells(survey, "survey")
  kept <- survey$labels
  for (name in names(models)) {
    model <- models[[name]]
    if (is.null(model$counts)) {
      stop_spec("model '", name, "' has no answer counts to apply the retention rule")
    }
    kept <- intersect(kept, model$labels[model$counts >= min_valid])
  }
  labels <- radix_sort(kept)
  list(
    survey = cells_subset(survey, labels),
    models = lapply(models, cells_subset, labels = labels)
  )
}
