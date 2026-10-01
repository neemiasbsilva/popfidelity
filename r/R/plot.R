#' Dot plot of accuracy, adaptability, structure and PFS for every subgroup of a scored table
#'
#' @param groups A table from [pfs_score_groups()].
#' @return A ggplot object.
#' @export
plot_components <- function(groups) {
  rlang::check_installed("ggplot2", reason = "to plot the components")
  groups <- as.data.frame(groups, stringsAsFactors = FALSE)
  components <- c(
    score_accuracy = "Accuracy",
    score_adaptability = "Adaptability",
    score_structure = "Structure",
    pfs = "PFS"
  )
  long <- do.call(rbind, lapply(names(components), function(column) {
    data.frame(
      group = groups$group,
      level = groups$level,
      component = factor(components[[column]], levels = unname(components)),
      value = groups[[column]],
      stringsAsFactors = FALSE
    )
  }))
  long$level <- factor(long$level, levels = rev(unique(groups$level)))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value, y = .data$level, colour = .data$component)) +
    ggplot2::geom_point(size = 2) +
    ggplot2::facet_grid(rows = ggplot2::vars(.data$group), scales = "free_y", space = "free_y") +
    ggplot2::scale_x_continuous(limits = c(0, 1)) +
    ggplot2::labs(x = "Score", y = NULL, colour = NULL) +
    ggplot2::theme_minimal()
}
