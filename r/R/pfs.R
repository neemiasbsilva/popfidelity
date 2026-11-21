SCORE_COLUMNS <- c(
  "score_accuracy", "score_adaptability", "score_structure", "score_center", "pfs", "pfs_with_center"
)

GROUP_COLUMNS <- c(
  "n_cells", "n_pairs", "n_respondents", "e_mean_nemd", "e_q10_nemd", "e_q25_nemd",
  "e_median_nemd", "e_q75_nemd", "e_q90_nemd", "d_survey", "d_model", "adaptability_ratio",
  "rho_structure", "rho_structure_p_value", "rho_orientation", "model_flat", "c_center_nemd",
  SCORE_COLUMNS, "binding_component"
)

PAIRED_METRICS <- c(
  "e_mean_nemd", "d_model", "adaptability_ratio", "rho_structure", "rho_orientation",
  "c_center_nemd", SCORE_COLUMNS
)

COMPONENTS <- c(
  score_accuracy = "accuracy",
  score_adaptability = "adaptability",
  score_structure = "structure"
)

GEOMETRIC_ACROSS_QUESTIONS <- c("pfs", "pfs_with_center")

#' Every named specification of the score from the paper's sensitivity analysis
#'
#' @return A tibble with one row per variant.
#' @export
pfs_variants <- function() {
  table <- rs_variant_catalogue()
  tibble::tibble(
    name = table$name,
    dispersion = table$dispersion,
    adaptability = table$adaptability,
    structure = table$structure,
    clipped = table$clipped != 0,
    aggregate = table$aggregate,
    weighted = table$weighted != 0
  )
}

#' One specification of the score; the default is the Population Fidelity Score of Anonymous (2026)
#'
#' @param name A variant name from [pfs_variants()], or the name of a new variant built on `based_on`.
#' @param dispersion `"median"` or `"mean"` between-cell distance.
#' @param adaptability `"symmetric"` or `"one_sided"` ratio score.
#' @param structure `"spearman"`, `"pearson"` or `"kendall"`.
#' @param clipped Clip the structure correlations at zero.
#' @param aggregate `"geometric"` or `"arithmetic"` mean of the components.
#' @param weighted Weight cell errors by respondent counts.
#' @param round_pairs Decimals the pairwise distances and cell means are rounded to before ranking, or `NULL`.
#' @param based_on A variant name whose settings a newly named variant starts from, or `NULL`.
#' @return A `popfidelity_variant` object.
#' @export
#' @examples
#' pfs_variant()
#' pfs_variant("kendall_structure")
#' pfs_variant("tied", round_pairs = 10, based_on = "default")
pfs_variant <- function(name = "default", dispersion = NULL, adaptability = NULL, structure = NULL,
                        clipped = NULL, aggregate = NULL, weighted = NULL, round_pairs = NULL,
                        based_on = NULL) {
  catalogue <- pfs_variants()
  row <- match(based_on %||% name, catalogue$name)
  if (is.na(row)) {
    stop_spec(
      "unknown variant '", based_on %||% name, "'; known variants: ",
      paste(catalogue$name, collapse = ", ")
    )
  }
  structure(
    list(
      name = name,
      dispersion = dispersion %||% catalogue$dispersion[[row]],
      adaptability = adaptability %||% catalogue$adaptability[[row]],
      structure = structure %||% catalogue$structure[[row]],
      clipped = clipped %||% catalogue$clipped[[row]],
      aggregate = aggregate %||% catalogue$aggregate[[row]],
      weighted = weighted %||% catalogue$weighted[[row]],
      round_pairs = round_pairs
    ),
    class = "popfidelity_variant"
  )
}

#' @export
print.popfidelity_variant <- function(x, ...) {
  cat(
    "<popfidelity_variant> ", x$name, ": ", x$dispersion, " dispersion, ", x$adaptability,
    " adaptability, ", x$structure, if (isTRUE(x$clipped)) " clipped" else " signed",
    " structure, ", x$aggregate, " mean", if (isTRUE(x$weighted)) ", weighted" else "",
    if (is.null(x$round_pairs)) "" else paste0(", pairs rounded to ", x$round_pairs),
    "\n",
    sep = ""
  )
  invisible(x)
}

as_variant_list <- function(variant, variants) {
  chosen <- if (is.null(variants)) list(variant) else variants
  if (inherits(chosen, "popfidelity_variant")) {
    chosen <- list(chosen)
  }
  for (item in chosen) {
    if (!inherits(item, "popfidelity_variant")) {
      stop_spec("variants must come from pfs_variant()")
    }
  }
  chosen
}

variant_arguments <- function(variants) {
  text <- function(field) vapply(variants, function(item) as.character(item[[field]]), character(1))
  flag <- function(field) vapply(variants, function(item) as.integer(isTRUE(item[[field]])), integer(1))
  list(
    names = text("name"),
    dispersion = text("dispersion"),
    adaptability = text("adaptability"),
    structure = text("structure"),
    clipped = flag("clipped"),
    aggregate = text("aggregate"),
    weighted = flag("weighted"),
    round_pairs = vapply(variants, function(item) {
      if (is.null(item$round_pairs)) -1L else as.integer(item$round_pairs)
    }, integer(1))
  )
}

typed_columns <- function(columns) {
  for (name in names(columns)) {
    values <- nan_to_na(columns[[name]])
    if (name %in% c("n_cells", "n_pairs", "base_n_cells", "base_n_pairs")) {
      values <- as.integer(values)
    } else if (name %in% c("model_flat", "base_model_flat")) {
      values <- values != 0
    } else if (name %in% c("binding_component", "base_binding_component")) {
      values <- empty_to_na(values)
    }
    columns[[name]] <- values
  }
  columns
}

scored_frame <- function(columns, keep_variant, wanted, identity) {
  columns <- typed_columns(columns)
  lead <- c("group", "level", if (keep_variant) "variant")
  with_identity(tibble::as_tibble(columns[c(lead, wanted)]), identity)
}

#' Population Fidelity of the pooled population and of every facet level, one row per subgroup
#'
#' @param survey,model Cells of the survey and of the model; scored on their common cells.
#' @param facets Facets, a facets spec, or `NULL` for the pooled population only.
#' @param variant A specification from [pfs_variant()].
#' @param variants A list of specifications; adds a `variant` column.
#' @param identity Named list of constant columns placed first.
#' @param threads Worker threads; `NULL` reads `popfidelity.threads` or `POPFIDELITY_THREADS`, else 2.
#' @return A tibble with one row per group, level and variant.
#' @export
#' @examples
#' toy <- example_toy()
#' pfs_score_groups(toy$survey, toy$M1)
pfs_score_groups <- function(survey, model, facets = NULL, variant = pfs_variant(), variants = NULL,
                             identity = NULL, threads = NULL) {
  aligned <- cells_align(survey, model)
  survey <- aligned[[1L]]
  model <- aligned[[2L]]
  chosen <- variant_arguments(as_variant_list(variant, variants))
  families <- facet_arguments(facets, survey$labels)
  columns <- rs_score_groups(
    as.double(survey$shares), as.double(model$shares),
    length(survey$labels), length(survey$options), survey$counts,
    families$names, families$levels, families$codes,
    chosen$names, chosen$dispersion, chosen$adaptability, chosen$structure,
    chosen$clipped, chosen$aggregate, chosen$weighted, chosen$round_pairs,
    resolve_threads(threads)
  )
  scored_frame(columns, !is.null(variants), GROUP_COLUMNS, identity)
}

#' Population Fidelity Score, its components and diagnostics on the cells both sides share
#'
#' @inheritParams pfs_score_groups
#' @return A one-row tibble.
#' @export
#' @examples
#' toy <- example_toy()
#' pfs_score(toy$survey, toy$M2)$pfs
pfs_score <- function(survey, model, variant = pfs_variant(), threads = NULL) {
  frame <- pfs_score_groups(survey, model, variant = variant, threads = threads)
  frame[1L, setdiff(names(frame), c("group", "level"))]
}

#' Each cell's normalised EMD, accuracy and Boelaert et al. quality band
#'
#' @inheritParams pfs_score_groups
#' @param ... Constant identity columns placed first.
#' @return A tibble with one row per common cell.
#' @export
pfs_score_cells <- function(survey, model, ...) {
  aligned <- cells_align(survey, model)
  survey <- aligned[[1L]]
  model <- aligned[[2L]]
  errors <- rs_cell_errors(
    as.double(survey$shares), as.double(model$shares),
    length(survey$labels), length(survey$options)
  )
  frame <- tibble::tibble(
    cell_id = survey$labels,
    nemd = errors,
    score_accuracy = pmin(pmax(1 - errors, 0), 1),
    quality_band = rs_quality_bands(errors)
  )
  with_identity(frame, list(...))
}

#' Name of the tuned-minus-base change of a metric
#'
#' @param metric A metric column such as `"pfs"`.
#' @return A column name.
#' @export
pfs_delta_column <- function(metric) {
  paste0("delta_", metric, "_vs_base")
}

#' A tuned and a base condition scored on the cells all three share, with base values and changes
#'
#' @inheritParams pfs_score_groups
#' @param survey Cells of the survey.
#' @param tuned,base Cells of the tuned and of the base condition.
#' @return A tibble with the tuned columns, `base_` columns and `delta_*_vs_base` changes.
#' @export
pfs_compare <- function(survey, tuned, base, facets = NULL, variant = pfs_variant(), variants = NULL,
                        identity = NULL, threads = NULL) {
  aligned <- cells_align(survey, tuned, base)
  survey <- aligned[[1L]]
  tuned <- aligned[[2L]]
  base <- aligned[[3L]]
  chosen <- variant_arguments(as_variant_list(variant, variants))
  families <- facet_arguments(facets, survey$labels)
  columns <- rs_compare(
    as.double(survey$shares), as.double(tuned$shares), as.double(base$shares),
    length(survey$labels), length(survey$options), survey$counts,
    families$names, families$levels, families$codes,
    chosen$names, chosen$dispersion, chosen$adaptability, chosen$structure,
    chosen$clipped, chosen$aggregate, chosen$weighted, chosen$round_pairs,
    resolve_threads(threads)
  )
  wanted <- c(
    GROUP_COLUMNS, paste0("base_", PAIRED_METRICS), "base_model_flat", "base_binding_component"
  )
  frame <- scored_frame(columns, !is.null(variants), wanted, identity)
  for (metric in PAIRED_METRICS) {
    frame[[pfs_delta_column(metric)]] <- frame[[metric]] - frame[[paste0("base_", metric)]]
  }
  frame
}

#' The smallest of accuracy, adaptability and structure in each row, skipping undefined ones
#'
#' @param frame A scored table.
#' @param prefix Column prefix, such as `"base_"`.
#' @return A character vector.
#' @export
pfs_binding_component <- function(frame, prefix = "") {
  columns <- paste0(prefix, names(COMPONENTS))
  values <- as.matrix(as.data.frame(frame)[columns])
  storage.mode(values) <- "double"
  vapply(seq_len(nrow(values)), function(row) {
    current <- values[row, ]
    if (all(is.na(current))) NA_character_ else unname(COMPONENTS[[which.min(current)]])
  }, character(1))
}

geometric_mean_of <- function(values) {
  values <- as.double(values)
  if (!length(values) || anyNA(values)) {
    return(NA_real_)
  }
  if (any(values <= 0)) {
    return(0)
  }
  exp(mean(log(values)))
}

mean_or_na <- function(values) {
  values <- as.double(values)
  values <- values[!is.na(values)]
  if (length(values)) mean(values) else NA_real_
}

#' Scores averaged over questions: geometric means for PFS, arithmetic means for everything else
#'
#' @param frame A scored table with a `question` column.
#' @param keys Columns that identify a condition.
#' @return A tibble with one row per condition and an `n_questions` column.
#' @export
pfs_across_questions <- function(frame, keys) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  if (!"question" %in% names(frame)) {
    stop_spec("the table needs a 'question' column")
  }
  flags <- names(frame)[vapply(frame, is.logical, logical(1)) & !names(frame) %in% keys]
  numeric <- names(frame)[vapply(frame, is.numeric, logical(1)) & !names(frame) %in% c(keys, "question")]
  rows <- group_rows(frame, keys)
  first <- vapply(rows, function(group) group[[1L]], integer(1))
  columns <- lapply(keys, function(key) frame[[key]][first])
  names(columns) <- keys
  columns$n_questions <- vapply(rows, function(group) {
    length(unique(stats::na.omit(frame$question[group])))
  }, integer(1))
  for (column in numeric) {
    values <- frame[[column]]
    if (column == "n_cells") {
      columns[[column]] <- vapply(rows, function(group) {
        defined <- values[group][!is.na(values[group])]
        if (length(defined)) as.integer(min(defined)) else NA_integer_
      }, integer(1))
    } else if (sub("^base_", "", column) %in% GEOMETRIC_ACROSS_QUESTIONS) {
      columns[[column]] <- vapply(rows, function(group) geometric_mean_of(values[group]), numeric(1))
    } else {
      columns[[column]] <- vapply(rows, function(group) mean_or_na(values[group]), numeric(1))
    }
  }
  for (flag in flags) {
    values <- frame[[flag]]
    columns[[flag]] <- vapply(rows, function(group) any(values[group], na.rm = TRUE), logical(1))
  }
  overall <- tibble::as_tibble(columns)
  if (all(names(COMPONENTS) %in% names(overall))) {
    overall$binding_component <- pfs_binding_component(overall)
  }
  if (all(paste0("base_", names(COMPONENTS)) %in% names(overall))) {
    overall$base_binding_component <- pfs_binding_component(overall, "base_")
    for (metric in PAIRED_METRICS) {
      if (all(c(metric, paste0("base_", metric)) %in% names(overall))) {
        overall[[pfs_delta_column(metric)]] <- overall[[metric]] - overall[[paste0("base_", metric)]]
      }
    }
  }
  overall
}

#' Replicate runs averaged per condition, with run-to-run SDs and pooled t-interval half-widths
#'
#' @param frame A scored table with one row per run.
#' @param keys Columns that identify a condition.
#' @param spread Numeric columns that get `_sd` and `_ci` columns.
#' @param pool_by `NULL` for one interval per row, `character()` to pool every row, or columns whose levels pool.
#' @param replicate Run column.
#' @param confidence Interval confidence.
#' @return A tibble with one row per condition.
#' @export
pfs_across_replicates <- function(frame, keys, spread = character(), pool_by = NULL,
                                  replicate = "replicate", confidence = 0.95) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  present <- keys[keys %in% names(frame)]
  rest <- setdiff(names(frame), c(present, replicate))
  flags <- rest[vapply(frame[rest], is.logical, logical(1))]
  numeric <- rest[vapply(frame[rest], is.numeric, logical(1)) & !rest %in% flags]
  rows <- group_rows(frame, present)
  first <- vapply(rows, function(group) group[[1L]], integer(1))
  columns <- lapply(present, function(key) frame[[key]][first])
  names(columns) <- present
  for (column in rest) {
    values <- frame[[column]]
    columns[[column]] <- if (column %in% flags) {
      vapply(rows, function(group) any(values[group], na.rm = TRUE), logical(1))
    } else if (column %in% numeric) {
      vapply(rows, function(group) mean_or_na(values[group]), numeric(1))
    } else {
      unlist(lapply(rows, function(group) first_defined(values[group])))
    }
  }
  runs <- vapply(rows, function(group) {
    length(unique(stats::na.omit(frame[[replicate]][group])))
  }, integer(1))
  columns$n_replicates <- runs
  measured <- spread[spread %in% numeric]
  for (column in measured) {
    values <- as.double(frame[[column]])
    columns[[paste0(column, "_sd")]] <- vapply(rows, function(group) {
      defined <- values[group][!is.na(values[group])]
      if (length(defined) > 1L) stats::sd(defined) else NA_real_
    }, numeric(1))
  }
  collapsed <- tibble::as_tibble(columns)
  blocks <- if (is.null(pool_by)) {
    as.list(seq_len(nrow(collapsed)))
  } else {
    group_rows(collapsed, pool_by)
  }
  for (column in measured) {
    deviations <- collapsed[[paste0(column, "_sd")]]
    interval <- rep(NA_real_, nrow(collapsed))
    for (block in blocks) {
      interval[block] <- rs_pooled_t_interval(
        as.double(deviations[block]), as.double(runs[block]), as.double(confidence)
      )
    }
    collapsed[[paste0(column, "_ci")]] <- nan_to_na(interval)
  }
  collapsed
}
