new_cells <- function(labels, options, shares, counts, question) {
  labels <- as.character(labels)
  options <- as.character(options)
  shares <- as.matrix(shares)
  if (nrow(shares) != length(labels) || ncol(shares) != length(options)) {
    stop_spec(
      "shares of shape ", nrow(shares), "x", ncol(shares), " for ", length(labels),
      " cells and ", length(options), " options"
    )
  }
  storage.mode(shares) <- "double"
  dimnames(shares) <- list(labels, options)
  if (anyDuplicated(labels)) {
    stop_spec("cell labels repeat")
  }
  if (length(options) < 2L) {
    stop_spec("a question needs at least two options")
  }
  if (any(!is.finite(shares))) {
    stop_spec("shares must be finite; drop cells without answers first")
  }
  if (length(labels)) {
    sums <- rowSums(shares)
    if (max(abs(sums - 1)) > 1e-6) {
      worst <- which.max(abs(sums - 1))
      stop_spec("cell '", labels[[worst]], "' sums to ", format(sums[[worst]], digits = 17), ", not 1")
    }
  }
  if (!is.null(counts)) {
    counts <- unname(as.double(counts))
    if (length(counts) != length(labels)) {
      stop_spec("one count per cell")
    }
  }
  structure(
    list(
      labels = labels,
      options = options,
      shares = shares,
      counts = counts,
      question = as.character(question)
    ),
    class = "popfidelity_cells"
  )
}

#' Cells of one question from a matrix of answer shares
#'
#' @param shares Matrix of answer shares, cell labels as row names, options as column names.
#' @param counts Respondents per cell, or `NULL`.
#' @param question Question id.
#' @return A `popfidelity_cells` object.
#' @export
#' @examples
#' shares <- rbind(A = c(yes = 0.2, no = 0.8), B = c(yes = 0.6, no = 0.4))
#' cells_from_matrix(shares, question = "toy")
cells_from_matrix <- function(shares, counts = NULL, question = "") {
  shares <- as.matrix(shares)
  if (is.null(rownames(shares)) || is.null(colnames(shares))) {
    stop_spec("shares need cell labels as row names and options as column names")
  }
  new_cells(rownames(shares), colnames(shares), shares, counts, question)
}

#' Cells of one question from a long table with one row per cell and option
#'
#' @param frame A data frame with columns for the cell, option and share.
#' @param question Question id to keep, or `NULL` for every row.
#' @param options Option order, or `NULL` for the order of first appearance.
#' @param cell,option,share,count Column names; `count` may be `NULL`.
#' @return A `popfidelity_cells` object with cells sorted by label.
#' @export
cells_from_long <- function(frame, question = NULL, options = NULL, cell = "cell_id",
                            option = "option", share = "share", count = "n") {
  block <- as.data.frame(frame, stringsAsFactors = FALSE)
  if (!is.null(question) && "question" %in% names(block)) {
    block <- block[as.character(block$question) == question, , drop = FALSE]
  }
  if (!nrow(block)) {
    stop_spec("no rows for question '", question %||% "", "'")
  }
  for (required in c(cell, option, share)) {
    if (!required %in% names(block)) {
      stop_spec("the long table has no '", required, "' column")
    }
  }
  cell_values <- as.character(block[[cell]])
  option_values <- as.character(block[[option]])
  found <- unique(option_values)
  order <- if (is.null(options)) found else as.character(options)
  unknown <- radix_sort(setdiff(found, order))
  if (length(unknown)) {
    stop_spec("options not in the question: ", paste(unknown, collapse = ", "))
  }
  if (anyDuplicated(paste(cell_values, option_values, sep = "\u001f"))) {
    stop_spec("a cell lists the same option twice")
  }
  labels <- radix_sort(unique(cell_values))
  shares <- matrix(0, nrow = length(labels), ncol = length(order))
  shares[cbind(match(cell_values, labels), match(option_values, order))] <- as.double(block[[share]])
  shares[is.na(shares)] <- 0
  counts <- NULL
  if (!is.null(count) && count %in% names(block)) {
    values <- suppressWarnings(as.double(block[[count]]))
    defined <- !is.na(values)
    per_cell <- values[defined][match(labels, cell_values[defined])]
    counts <- if (all(is.na(per_cell))) NULL else per_cell
  }
  name <- question %||% if ("question" %in% names(block)) as.character(block$question[[1L]]) else ""
  new_cells(labels, order, shares, counts, name)
}

#' Cells of one question from a table with one column per option
#'
#' @param frame A data frame with a cell column and one column per option.
#' @param options Option columns in response order.
#' @param cell Cell label column.
#' @param count Respondent count column, or `NULL`.
#' @param question Question id.
#' @param normalise Divide each row by its total.
#' @return A `popfidelity_cells` object with cells sorted by label.
#' @export
cells_from_wide <- function(frame, options, cell = "cell_id", count = NULL, question = "",
                            normalise = FALSE) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  labels <- as.character(frame[[cell]])
  order <- order(labels, method = "radix")
  shares <- as.matrix(frame[order, options, drop = FALSE])
  storage.mode(shares) <- "double"
  if (normalise) {
    totals <- rowSums(shares)
    shares <- shares / ifelse(totals > 0, totals, NA_real_)
  }
  counts <- if (is.null(count)) NULL else as.double(frame[[count]][order])
  new_cells(labels[order], options, shares, counts, question)
}

#' The canonical long table of cells, with constant identity columns
#'
#' @param cells Cells.
#' @param ... Identity columns such as `source = "gpt"`.
#' @return A tibble with `cell_id`, `question`, `option`, `share`, `n` and the identity columns.
#' @export
cells_to_long <- function(cells, ...) {
  check_cells(cells)
  identity <- list(...)
  rows <- length(cells$labels)
  width <- length(cells$options)
  frame <- tibble::tibble(
    cell_id = rep(cells$labels, each = width),
    question = rep(cells$question, rows * width),
    option = rep(cells$options, times = rows),
    share = as.vector(t(cells$shares)),
    n = if (is.null(cells$counts)) rep(NA_real_, rows * width) else rep(cells$counts, each = width)
  )
  for (name in names(identity)) {
    frame[[name]] <- identity[[name]]
  }
  frame
}

#' These cells restricted to the given labels, in that order
#'
#' @param cells Cells.
#' @param labels Cell labels to keep.
#' @return Cells.
#' @export
cells_subset <- function(cells, labels) {
  check_cells(cells)
  labels <- as.character(labels)
  rows <- match(labels, cells$labels)
  if (anyNA(rows)) {
    stop_spec("cells not present: ", paste(utils::head(labels[is.na(rows)], 5L), collapse = ", "))
  }
  new_cells(
    labels,
    cells$options,
    cells$shares[rows, , drop = FALSE],
    if (is.null(cells$counts)) NULL else cells$counts[rows],
    cells$question
  )
}

#' Labels present in every group of cells, sorted
#'
#' @param ... Cells.
#' @return A character vector.
#' @export
cells_common_labels <- function(...) {
  groups <- list(...)
  if (!length(groups)) {
    return(character())
  }
  radix_sort(Reduce(intersect, lapply(groups, function(group) check_cells(group)$labels)))
}

#' Groups of cells restricted to their common cells, in sorted order; options must agree
#'
#' @param ... Cells.
#' @return A list of cells, named as the arguments.
#' @export
cells_align <- function(...) {
  groups <- list(...)
  if (!length(groups)) {
    return(list())
  }
  for (group in groups) {
    check_cells(group)
  }
  options <- groups[[1L]]$options
  for (group in groups[-1L]) {
    if (!identical(group$options, options)) {
      stop_spec(
        "options differ: ", paste(options, collapse = ", "), " and ",
        paste(group$options, collapse = ", ")
      )
    }
  }
  labels <- do.call(cells_common_labels, unname(groups))
  if (!length(labels)) {
    stop_spec("the groups share no cells")
  }
  lapply(groups, cells_subset, labels = labels)
}

#' Every question of a long table as cells, keyed by question id
#'
#' @param frame A long table with a `question` column.
#' @param questions Question ids to keep, or `NULL` for all in order of appearance.
#' @param options Named list of option orders by question, or `NULL`.
#' @return A named list of cells.
#' @export
cells_by_question <- function(frame, questions = NULL, options = NULL) {
  if (!"question" %in% names(frame)) {
    stop_spec("a long table needs a 'question' column")
  }
  names <- if (is.null(questions)) unique(as.character(frame$question)) else as.character(questions)
  stats::setNames(
    lapply(names, function(name) {
      cells_from_long(frame, question = name, options = options[[name]])
    }),
    names
  )
}

#' @export
print.popfidelity_cells <- function(x, ...) {
  cat(
    "<popfidelity_cells> ", if (nzchar(x$question)) x$question else "(no question)", ": ",
    length(x$labels), " cells, ", length(x$options), " options (",
    paste(utils::head(x$options, 6L), collapse = ", "),
    if (length(x$options) > 6L) ", ..." else "", ")\n",
    sep = ""
  )
  invisible(x)
}
