`%||%` <- function(left, right) if (is.null(left)) right else left

stop_spec <- function(...) {
  stop(paste0(...), call. = FALSE)
}

resolve_threads <- function(threads) {
  if (!is.null(threads)) {
    return(max(as.integer(threads), 0L))
  }
  configured <- getOption("popfidelity.threads", Sys.getenv("POPFIDELITY_THREADS", ""))
  configured <- trimws(as.character(configured))
  if (length(configured) == 1L && grepl("^[0-9]+$", configured)) as.integer(configured) else 2L
}

as_distributions <- function(value) {
  if (inherits(value, "popfidelity_cells")) {
    return(value$shares)
  }
  if (is.data.frame(value)) {
    value <- as.matrix(value)
  }
  if (is.null(dim(value))) {
    value <- matrix(value, nrow = 1L)
  }
  if (length(dim(value)) != 2L) {
    stop_spec("expected one distribution or a matrix with one distribution per row")
  }
  storage.mode(value) <- "double"
  value
}

as_number_or_null <- function(value) {
  if (is.null(value)) NULL else as.double(value)
}

nan_to_na <- function(values) {
  if (is.double(values)) {
    values[is.nan(values)] <- NA_real_
  }
  values
}

empty_to_na <- function(values) {
  values[!is.na(values) & values == ""] <- NA_character_
  values
}

radix_sort <- function(values) {
  sort(values, method = "radix")
}

first_defined <- function(values) {
  defined <- values[!is.na(values)]
  if (length(defined)) defined[[1L]] else values[NA_integer_][1L]
}

group_rows <- function(frame, keys) {
  rows <- seq_len(nrow(frame))
  if (!length(keys)) {
    return(list(rows))
  }
  parts <- lapply(keys, function(key) {
    values <- frame[[key]]
    ifelse(is.na(values), "\u0001", paste0("\u0002", as.character(values)))
  })
  joined <- do.call(paste, c(parts, sep = "\u001f"))
  unname(split(rows, factor(joined, levels = unique(joined))))
}

with_identity <- function(frame, identity) {
  if (!length(identity)) {
    return(frame)
  }
  tibble::add_column(frame, !!!identity, .before = 1L)
}

check_cells <- function(value, argument = "cells") {
  if (!inherits(value, "popfidelity_cells")) {
    stop_spec("`", argument, "` must be cells from cells_from_matrix(), cells_from_long() or read_cells()")
  }
  invisible(value)
}

span_positions <- function(options, positions) {
  if (is.null(positions)) {
    return(as.double(seq_len(options) - 1L))
  }
  as.double(positions)
}
