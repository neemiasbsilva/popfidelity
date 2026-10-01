TEXT_COLUMNS <- c("cell_id", "question", "option", "source", "model", "mode", "run", "prompt_id", "profile_id")

#' A CSV, TSV, Parquet or JSON-lines table, chosen by the file suffix
#'
#' @param path Path to the table.
#' @return A tibble.
#' @export
read_table <- function(path) {
  suffix <- tolower(tools::file_ext(path))
  if (suffix == "parquet") {
    rlang::check_installed("arrow", reason = "to read Parquet tables")
    return(tibble::as_tibble(arrow::read_parquet(path)))
  }
  if (suffix %in% c("jsonl", "ndjson")) {
    connection <- file(path, encoding = "UTF-8")
    return(tibble::as_tibble(jsonlite::stream_in(connection, verbose = FALSE)))
  }
  separator <- if (suffix %in% c("tsv", "tab")) "\t" else ","
  header <- names(utils::read.csv(path, sep = separator, nrows = 1L, check.names = FALSE))
  text <- intersect(header, TEXT_COLUMNS)
  classes <- if (length(text)) stats::setNames(rep("character", length(text)), text) else NA
  frame <- utils::read.csv(
    path,
    sep = separator,
    check.names = FALSE,
    stringsAsFactors = FALSE,
    encoding = "UTF-8",
    na.strings = c("", "NA"),
    colClasses = classes
  )
  for (name in setdiff(names(frame), text)) {
    values <- frame[[name]]
    if (is.character(values) && any(!is.na(values)) && all(values %in% c("True", "False", NA))) {
      frame[[name]] <- values == "True"
    }
  }
  tibble::as_tibble(frame)
}

csv_field <- function(values) {
  needs_quotes <- !is.na(values) & grepl("[,\"\r\n]", values)
  values[needs_quotes] <- paste0("\"", gsub("\"", "\"\"", values[needs_quotes], fixed = TRUE), "\"")
  values
}

#' Write a table as CSV, or Parquet by suffix, creating the folder; numbers keep 17 digits
#'
#' @param frame A data frame.
#' @param path Destination path.
#' @return `path`, invisibly.
#' @export
write_table <- function(frame, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  if (tolower(tools::file_ext(path)) == "parquet") {
    rlang::check_installed("arrow", reason = "to write Parquet tables")
    arrow::write_parquet(frame, path)
    return(invisible(path))
  }
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  for (name in names(frame)) {
    values <- frame[[name]]
    frame[[name]] <- if (is.double(values)) {
      ifelse(is.na(values), NA_character_, sprintf("%.17g", values))
    } else if (is.logical(values)) {
      ifelse(is.na(values), NA_character_, ifelse(values, "True", "False"))
    } else {
      csv_field(as.character(values))
    }
  }
  names(frame) <- csv_field(names(frame))
  utils::write.table(
    frame, path,
    sep = ",", row.names = FALSE, na = "", quote = FALSE, fileEncoding = "UTF-8"
  )
  invisible(path)
}

#' Every question of a long cells table, keyed by question, after keeping rows that match the filters
#'
#' @param path Path to a long cells table.
#' @param questions Questions from [read_questions()] for option orders, or `NULL`.
#' @param ... Filters such as `source = "M1"`.
#' @return A named list of cells.
#' @export
#' @examples
#' survey <- read_cells(example_path("toy", "survey_cells.csv"))
#' names(survey)
read_cells <- function(path, questions = NULL, ...) {
  frame <- read_table(path)
  filters <- list(...)
  for (column in names(filters)) {
    if (!column %in% names(frame)) {
      stop_spec("no '", column, "' column to filter on")
    }
    frame <- frame[as.character(frame[[column]]) == as.character(filters[[column]]), , drop = FALSE]
  }
  if (!nrow(frame)) {
    stop_spec("no cells in ", path, " for the filters")
  }
  if (!"question" %in% names(frame)) {
    stop_spec(path, " has no 'question' column")
  }
  names <- unique(as.character(frame$question))
  stats::setNames(lapply(names, function(name) {
    options <- if (is.null(questions) || is.null(questions[[name]])) NULL else questions[[name]]$labels
    cells_from_long(frame, question = name, options = options)
  }), names)
}

#' Write cells as one long table with constant identity columns such as `source` or `mode`
#'
#' @param cells A list of cells.
#' @param path Destination path.
#' @param ... Identity columns.
#' @return `path`, invisibly.
#' @export
write_cells <- function(cells, path, ...) {
  if (inherits(cells, "popfidelity_cells")) {
    cells <- list(cells)
  }
  frame <- do.call(rbind, lapply(cells, cells_to_long, ...))
  write_table(frame, path)
}

record_value <- function(record, field, default = NA) {
  value <- record[[field]]
  if (is.null(value)) default else value
}

#' Every record under a run directory or in one JSON-lines file, the latest per prompt, flattened
#'
#' @param path A run directory or a JSON-lines file written by the elicitation.
#' @return A tibble with one row per question, mode and prompt; `shares` is a list column.
#' @export
read_records <- function(path) {
  files <- if (dir.exists(path)) {
    radix_sort(list.files(path, pattern = "\\.jsonl$", recursive = TRUE, full.names = TRUE))
  } else {
    path
  }
  records <- unlist(lapply(files, function(file) {
    lines <- readLines(file, encoding = "UTF-8", warn = FALSE)
    lapply(lines[nzchar(trimws(lines))], jsonlite::parse_json)
  }), recursive = FALSE)
  keys <- vapply(records, function(record) {
    paste(record$question, record$mode, record$prompt_id, sep = "\u001f")
  }, character(1))
  order <- unique(keys)
  last <- vapply(split(seq_along(keys), factor(keys, levels = order)), max, integer(1))
  latest <- records[unname(last)]
  text <- function(record, field) {
    value <- record_value(record, field, NA_character_)
    if (is.null(value)) NA_character_ else as.character(value)
  }
  results <- lapply(latest, function(record) record$result %||% list())
  tibble::tibble(
    run = vapply(latest, text, character(1), field = "run", USE.NAMES = FALSE),
    question = vapply(latest, text, character(1), field = "question", USE.NAMES = FALSE),
    mode = vapply(latest, text, character(1), field = "mode", USE.NAMES = FALSE),
    prompt_id = vapply(latest, text, character(1), field = "prompt_id", USE.NAMES = FALSE),
    profile_id = vapply(latest, text, character(1), field = "profile_id", USE.NAMES = FALSE),
    status = vapply(latest, text, character(1), field = "status", USE.NAMES = FALSE),
    answer = vapply(results, text, character(1), field = "answer", USE.NAMES = FALSE),
    mass = vapply(results, function(result) {
      as.double(record_value(result, "mass", NA_real_))
    }, numeric(1), USE.NAMES = FALSE),
    shares = unname(lapply(results, function(result) {
      if (is.null(result$shares)) NULL else vapply(result$shares, as.double, numeric(1))
    })),
    attempts = vapply(latest, function(record) {
      as.double(record_value(record, "attempt_count", NA_real_))
    }, numeric(1), USE.NAMES = FALSE)
  )
}
