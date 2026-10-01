REPORT_COMPONENTS <- c("score_accuracy", "score_adaptability", "score_structure", "pfs", "score_center")

markdown_table <- function(frame, columns) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  header <- paste0("| ", paste(columns, collapse = " | "), " |")
  rule <- paste0("| ", paste(rep("---", length(columns)), collapse = " | "), " |")
  cells <- lapply(columns, function(column) {
    values <- frame[[column]]
    if (is.double(values)) {
      ifelse(is.na(values), "nan", sprintf("%.3f", values))
    } else if (is.logical(values)) {
      ifelse(is.na(values), "None", ifelse(values, "True", "False"))
    } else {
      ifelse(is.na(values), "None", as.character(values))
    }
  })
  rows <- if (nrow(frame)) do.call(paste, c(cells, sep = " | ")) else character()
  c(header, rule, if (length(rows)) paste0("| ", rows, " |"))
}

#' A short Markdown report: the population rows, then the subgroups with the lowest PFS
#'
#' @param groups A table from [pfs_score_groups()].
#' @param title Report title.
#' @param worst Number of subgroups listed.
#' @return A single string.
#' @export
report_markdown <- function(groups, title = "Population fidelity", worst = 5L) {
  groups <- as.data.frame(groups, stringsAsFactors = FALSE)
  identity <- intersect(c("question", "source", "model", "mode", "variant"), names(groups))
  population <- groups[groups$group == "population", , drop = FALSE]
  parts <- c(paste0("# ", title), "", "## Population", "")
  parts <- c(parts, markdown_table(population, c(identity, REPORT_COMPONENTS, "binding_component")))
  subgroups <- groups[groups$group != "population", , drop = FALSE]
  if (nrow(subgroups)) {
    lowest <- utils::head(subgroups[order(subgroups$pfs, method = "radix"), , drop = FALSE], worst)
    parts <- c(parts, "", paste0("## The ", worst, " subgroups with the lowest PFS"), "")
    parts <- c(parts, markdown_table(lowest, c(identity, "group", "level", "n_cells", REPORT_COMPONENTS)))
  }
  parts <- c(
    parts, "",
    paste0(
      "PFS is the geometric mean of accuracy, adaptability and structure ",
      "(da Silva et al., 2026); centre alignment is reported beside it, not inside it."
    ),
    ""
  )
  paste(parts, collapse = "\n")
}
