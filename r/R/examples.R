toy_cells <- function(shares) {
  matrix <- cbind(yes = shares, no = 1 - shares)
  rownames(matrix) <- LETTERS[seq_along(shares)]
  cells_from_matrix(matrix, question = "toy")
}

#' The four-cell binary example of the Population Fidelity paper: the survey and models M1 to M3
#'
#' @return A named list of cells: `survey`, `M1`, `M2` and `M3`.
#' @export
#' @examples
#' toy <- example_toy()
#' pfs_score(toy$survey, toy$M1)$pfs
example_toy <- function() {
  list(
    survey = toy_cells(c(0.2, 0.4, 0.6, 0.8)),
    M1 = toy_cells(c(0.15, 0.25, 0.35, 0.45)),
    M2 = toy_cells(c(0, 0.2, 0.4, 0.6)),
    M3 = toy_cells(c(0, 0.3, 0.6, 0.3))
  )
}

#' Path to a file of the bundled examples
#'
#' @param ... Path components under the package's `extdata` folder, such as `"toy", "survey_cells.csv"`.
#' @return A file path.
#' @export
example_path <- function(...) {
  system.file("extdata", ..., package = "popfidelity", mustWork = TRUE)
}
