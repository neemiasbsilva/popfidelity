MISSING_TOKENS <- c("", "NA", "nan", "NaN", "None", "<NA>")

clean_levels <- function(values, missing) {
  text <- as.character(values)
  text[is.na(values) | text %in% missing] <- NA_character_
  text
}

ordered_levels <- function(values, order) {
  present <- radix_sort(unique(values[!is.na(values)]))
  if (is.null(order)) {
    return(present)
  }
  order <- as.character(order)
  c(order[order %in% present], present[!present %in% order])
}

new_facets <- function(cells, families) {
  structure(list(cells = as.character(cells), families = families), class = "popfidelity_facets")
}

#' Facets from a table with one row per cell and one column per demographic family
#'
#' @param frame A data frame with a cell column and one column per family.
#' @param cell Cell label column.
#' @param families Family columns, or `NULL` for every other column.
#' @param orders Named list of level orders by family; unlisted levels follow, sorted.
#' @param missing Values read as a missing level.
#' @return A `popfidelity_facets` object.
#' @export
facets_from_frame <- function(frame, cell = "cell_id", families = NULL, orders = NULL,
                              missing = MISSING_TOKENS) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  if (!cell %in% names(frame)) {
    stop_spec("no '", cell, "' column to identify cells")
  }
  if (anyDuplicated(frame[[cell]])) {
    stop_spec("cells repeat in the '", cell, "' column")
  }
  names <- if (is.null(families)) setdiff(names(frame), cell) else as.character(families)
  absent <- setdiff(names, names(frame))
  if (length(absent)) {
    stop_spec("facet columns missing: ", paste(absent, collapse = ", "))
  }
  built <- lapply(names, function(name) {
    assignment <- clean_levels(frame[[name]], missing)
    list(name = name, levels = ordered_levels(assignment, orders[[name]]), assignment = assignment)
  })
  new_facets(frame[[cell]], built)
}

#' Facets read off respondent rows; every respondent of a cell must share each level
#'
#' @param respondents A data frame with one row per respondent.
#' @param families Family columns.
#' @param cell Cell label column.
#' @param orders Named list of level orders by family.
#' @param missing Values read as a missing level.
#' @return A `popfidelity_facets` object with cells sorted by label.
#' @export
facets_from_respondents <- function(respondents, families, cell = "cell_id", orders = NULL,
                                    missing = MISSING_TOKENS) {
  respondents <- as.data.frame(respondents, stringsAsFactors = FALSE)
  labels <- as.character(respondents[[cell]])
  cleaned <- lapply(families, function(name) clean_levels(respondents[[name]], missing))
  signature <- do.call(paste, c(
    lapply(cleaned, function(values) ifelse(is.na(values), "\u0001", values)),
    sep = "\u001f"
  ))
  mixed <- which(signature != signature[match(labels, labels)])
  if (length(mixed)) {
    stop_spec(
      "cell '", labels[[mixed[[1L]]]],
      "' mixes levels; derive facets from cell labels"
    )
  }
  first <- which(!duplicated(labels))
  first <- first[order(labels[first], method = "radix")]
  frame <- data.frame(labels[first], stringsAsFactors = FALSE)
  names(frame) <- cell
  for (index in seq_along(families)) {
    frame[[families[[index]]]] <- cleaned[[index]][first]
  }
  facets_from_frame(frame, cell = cell, families = families, orders = orders, missing = missing)
}

facet_spec_from_list <- function(raw) {
  version <- as.numeric(raw$schema_version %||% 1)
  if (version != 1) {
    stop_spec("facets spec version ", version, " is not 1")
  }
  entries <- raw$families
  if (!length(entries)) {
    stop_spec("a facets spec needs a non-empty 'families' list")
  }
  names <- character()
  orders <- list()
  for (entry in entries) {
    if (!is.list(entry)) {
      names <- c(names, yaml_text(entry))
      next
    }
    name <- yaml_text(entry$name)
    names <- c(names, name)
    if (!is.null(entry$levels)) {
      orders[[name]] <- vapply(entry$levels, yaml_text, character(1))
    }
  }
  labels <- raw$labels %||% list()
  derive <- labels$derive %||% list()
  structure(
    list(
      families = names,
      orders = orders,
      pattern = if (is.null(labels$pattern)) NULL else yaml_text(labels$pattern),
      derive = derive,
      missing = if (is.null(raw$missing)) MISSING_TOKENS else vapply(raw$missing, yaml_text, character(1))
    ),
    class = "popfidelity_facet_spec"
  )
}

#' Read a facets YAML spec: family order, level orders and how to read families off cell labels
#'
#' @param path Path to the YAML file.
#' @return A `popfidelity_facet_spec` object.
#' @export
read_facets <- function(path) {
  raw <- read_yaml_spec(path)
  if (!is.list(raw)) {
    stop_spec(path, " is not a facets spec")
  }
  facet_spec_from_list(raw)
}

#' Facets parsed from cell labels with a spec's pattern and derived families
#'
#' @param spec A facets spec from [read_facets()].
#' @param labels Cell labels.
#' @return A `popfidelity_facets` object with cells sorted by label.
#' @export
facets_from_labels <- function(spec, labels) {
  if (is.null(spec$pattern)) {
    stop_spec("this facets spec has no label pattern")
  }
  labels <- radix_sort(unique(as.character(labels)))
  found <- regexpr(paste0("^(?:", spec$pattern, ")$"), labels, perl = TRUE)
  if (any(found == -1L)) {
    stop_spec("cell label '", labels[found == -1L][[1L]], "' does not match the facets pattern")
  }
  values <- list()
  starts <- attr(found, "capture.start")
  lengths <- attr(found, "capture.length")
  groups <- attr(found, "capture.names") %||% character()
  for (index in seq_along(groups)) {
    name <- groups[[index]]
    if (!nzchar(name)) {
      next
    }
    text <- substring(labels, starts[, index], starts[, index] + lengths[, index] - 1L)
    text[starts[, index] == -1L] <- NA_character_
    values[[name]] <- text
  }
  for (name in names(spec$derive)) {
    rule <- spec$derive[[name]]
    source <- values[[yaml_text(rule$from)]]
    if (is.null(source)) {
      values[[name]] <- rep(NA_character_, length(labels))
      next
    }
    mapping <- rule$map %||% list()
    targets <- vapply(mapping, yaml_text, character(1))
    mapped <- unname(targets[match(source, names(mapping))])
    values[[name]] <- ifelse(is.na(mapped), source, mapped)
  }
  frame <- data.frame(cell_id = labels, stringsAsFactors = FALSE)
  for (name in spec$families) {
    frame[[name]] <- values[[name]] %||% rep(NA_character_, length(labels))
  }
  facets_from_frame(frame, families = spec$families, orders = spec$orders, missing = spec$missing)
}

#' Facets from a per-cell table with a spec's families and level orders
#'
#' @param spec A facets spec from [read_facets()].
#' @param frame A data frame with one row per cell.
#' @param cell Cell label column.
#' @return A `popfidelity_facets` object.
#' @export
facets_from_spec_frame <- function(spec, frame, cell = "cell_id") {
  facets_from_frame(frame, cell = cell, families = spec$families, orders = spec$orders, missing = spec$missing)
}

#' The facets of the given cells, in their order; unknown cells raise an error
#'
#' @param facets Facets.
#' @param labels Cell labels.
#' @return A `popfidelity_facets` object.
#' @export
facets_for_cells <- function(facets, labels) {
  labels <- as.character(labels)
  rows <- match(labels, facets$cells)
  if (anyNA(rows)) {
    stop_spec("no facets for cells: ", paste(utils::head(labels[is.na(rows)], 5L), collapse = ", "))
  }
  new_facets(labels, lapply(facets$families, function(family) {
    list(name = family$name, levels = family$levels, assignment = family$assignment[rows])
  }))
}

#' One row per cell and one column per demographic family
#'
#' @param facets Facets.
#' @return A tibble.
#' @export
facets_to_frame <- function(facets) {
  columns <- c(
    list(cell_id = facets$cells),
    stats::setNames(
      lapply(facets$families, function(family) family$assignment),
      vapply(facets$families, function(family) family$name, character(1))
    )
  )
  tibble::as_tibble(columns)
}

facet_arguments <- function(facets, labels) {
  if (is.null(facets)) {
    return(list(names = character(), levels = list(), codes = list()))
  }
  if (inherits(facets, "popfidelity_facet_spec")) {
    facets <- facets_from_labels(facets, labels)
  }
  known <- facets_for_cells(facets, labels)
  list(
    names = vapply(known$families, function(family) family$name, character(1)),
    levels = lapply(known$families, function(family) as.character(family$levels)),
    codes = lapply(known$families, function(family) {
      codes <- match(family$assignment, family$levels) - 1L
      codes[is.na(codes)] <- -1L
      as.integer(codes)
    })
  )
}

#' @export
print.popfidelity_facets <- function(x, ...) {
  cat("<popfidelity_facets> ", length(x$cells), " cells; families: ",
    paste(vapply(x$families, function(family) {
      paste0(family$name, " (", length(family$levels), ")")
    }, character(1)), collapse = ", "), "\n",
    sep = ""
  )
  invisible(x)
}

#' @export
print.popfidelity_facet_spec <- function(x, ...) {
  cat("<popfidelity_facet_spec> families: ", paste(x$families, collapse = ", "), "\n", sep = "")
  invisible(x)
}
