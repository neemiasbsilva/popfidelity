suppressPackageStartupMessages(library(popfidelity))

arguments <- commandArgs(trailingOnly = TRUE)
folder <- arguments[[1L]]
output <- file.path(folder, "r")
dir.create(output, recursive = TRUE, showWarnings = FALSE)
save_table <- function(frame, name) write_table(frame, file.path(output, paste0(name, ".csv")))

questions <- read_questions(file.path(folder, "questions.yaml"))
spec <- read_facets(file.path(folder, "facets.yaml"))
sources <- c("survey", "tuned", "base", "mixed")
loaded <- lapply(sources, function(source) {
  read_cells(file.path(folder, "cells.csv"), questions, source = source)
})
names(loaded) <- sources
survey <- loaded$survey
tuned <- loaded$tuned
base <- loaded$base
mixed <- loaded$mixed
variants <- c(
  lapply(pfs_variants()$name, pfs_variant),
  list(pfs_variant("rounded", round_pairs = 10, based_on = "default"))
)

groups <- list()
paired <- list()
scored_cells <- list()
distances <- list()
runs <- list()
for (question in c("q1", "q2")) {
  facets <- facets_from_labels(spec, survey[[question]]$labels)
  identity <- list(question = question)
  groups[[question]] <- pfs_score_groups(
    survey[[question]], tuned[[question]], facets,
    variants = variants, identity = identity
  )
  paired[[question]] <- pfs_compare(
    survey[[question]], tuned[[question]], base[[question]], facets,
    variants = variants, identity = identity
  )
  scored_cells[[question]] <- pfs_score_cells(survey[[question]], tuned[[question]], question = question)
  for (metric in metric_names()) {
    values <- metric_distance(survey[[question]], tuned[[question]], metric)
    distances[[length(distances) + 1L]] <- data.frame(
      question = rep(question, length(values)),
      metric = rep(metric, length(values)),
      cell_id = survey[[question]]$labels,
      value = values,
      stringsAsFactors = FALSE
    )
  }
  models <- list(tuned, base, mixed)
  for (run in 1:3) {
    runs[[length(runs) + 1L]] <- pfs_score_groups(
      survey[[question]], models[[run]][[question]], facets,
      identity = list(question = question, model = "m", replicate = run)
    )
  }
}
groups_table <- do.call(rbind, groups)
save_table(groups_table, "groups")
save_table(do.call(rbind, paired), "paired")
save_table(do.call(rbind, scored_cells), "cells")
save_table(do.call(rbind, distances), "distances")
save_table(pfs_across_questions(groups_table, c("variant", "group", "level")), "overall")
save_table(
  pfs_across_replicates(
    do.call(rbind, runs), c("question", "model", "group", "level"),
    spread = c("pfs", "score_accuracy"), pool_by = "question"
  ),
  "replicates"
)

first <- survey$q1
model <- tuned$q1
counted <- cells_from_matrix(model$shares, counts = first$counts, question = model$question)
facets <- facets_from_labels(spec, first$labels)
save_table(
  data.frame(nemd = metric_pairwise(first), total_variation = metric_pairwise(first, "total_variation")),
  "pairwise"
)
save_table(
  tibble::tibble(
    cell_id = first$labels,
    entropy = metric_entropy(first),
    normalised_entropy = metric_normalised_entropy(first),
    effective_categories = metric_effective_categories(first),
    collision = metric_collision(first),
    modal_concentration = metric_modal_concentration(first),
    normalised_variance = dispersion_normalised_variance(first),
    opinionqa_alignment = align_opinionqa_alignment(first$shares, model$shares),
    globalopinionqa_similarity = align_globalopinionqa_similarity(first$shares, model$shares),
    subpop_distance = align_subpop_distance(first$shares, model$shares)
  ),
  "summaries"
)
save_table(uncertainty_bootstrap(first, model, draws = 200, seed = 7), "bootstrap")
save_table(uncertainty_permutation_null(first, model, draws = 99, seed = 7), "permutation")
save_table(dispersion_support_collapse(first, model, threshold = 0.05), "support")
save_table(dispersion_modal_collapse(first, model), "modal")
save_table(structure_quality_table(first, model), "quality")
save_table(baseline_null_scores(first, seed = 11), "nulls")
save_table(align_threshold_curve(metric_distance(first, model, "nemd")), "curve")

prefixed <- function(values, prefix) stats::setNames(values, paste0(prefix, names(values)))
measures <- c(
  list(
    sd_ratio_pooled = dispersion_sd_ratio(first, model),
    sd_ratio_within = dispersion_sd_ratio(first, model, within = TRUE)
  ),
  dispersion_diversity_ratios(first, model),
  dispersion_stereotyping(first, counted),
  prefixed(dispersion_association(first), "association_"),
  dispersion_gap_inflation(first, model, facets, "age", from_option = 4),
  prefixed(align_meister(first$shares, model$shares), "meister_"),
  list(
    simbench = align_simbench(first$shares, model$shares),
    simbench_per_item = align_simbench(first$shares, model$shares, per_item = TRUE),
    opinionqa_representativeness = align_opinionqa_representativeness(list(list(first$shares, model$shares))),
    opinionqa_steerability = align_opinionqa_steerability(
      list(first$shares[1, ], first$shares[2, ]),
      list(model$shares[1:3, ], model$shares[4:6, ])
    ),
    subpop_noise_floor = align_subpop_noise_floor(first$shares[1, ], 100, draws = 200, seed = 5)
  ),
  prefixed(structure_test(first, model, permutations = 199, seed = 3), "mantel_")
)
survey_pairs <- metric_pairwise(first)
model_pairs <- metric_pairwise(model)
for (method in c("spearman", "pearson", "kendall")) {
  result <- structure_correlation(survey_pairs, model_pairs, method)
  measures[[method]] <- result$statistic
  measures[[paste0(method, "_p_value")]] <- result$p_value
}
ratings <- first$shares[, 1:4] * 10
fleiss <- rbind(
  c(0, 0, 0, 0, 14), c(0, 2, 6, 4, 2), c(0, 0, 3, 5, 6), c(0, 3, 9, 2, 0), c(2, 2, 8, 1, 1),
  c(7, 7, 0, 0, 0), c(3, 2, 6, 3, 0), c(2, 5, 3, 2, 2), c(6, 5, 2, 1, 0), c(0, 2, 2, 3, 7)
)
measures$icc_oneway <- reliability_icc(ratings, "oneway")
measures$icc_consistency_average <- reliability_icc(ratings, "consistency", average = TRUE)
measures$icc_agreement <- reliability_icc(ratings, "agreement")
measures$cronbach_alpha <- reliability_cronbach_alpha(ratings)
measures$krippendorff_ordinal <- reliability_krippendorff_alpha(round(ratings), "ordinal")
measures$krippendorff_interval <- reliability_krippendorff_alpha(round(ratings), "interval")
measures$fleiss_kappa <- reliability_fleiss_kappa(fleiss)
measures$above_null <- baseline_above_null(0.8, 0.3)
measures$t_quantile <- uncertainty_t_quantile(0.975, 7.5)
interval <- uncertainty_mean_interval(c(0.31, 0.35, 0.29))
measures$mean_interval_centre <- interval$mean
measures$mean_interval_half <- interval$half_width
pooled <- uncertainty_pooled_t_interval(c(0.1, 0.2, NA), c(3, 2, 1))
for (index in seq_along(pooled)) {
  measures[[paste0("pooled_interval_", index)]] <- pooled[[index]]
}
alignment <- data.frame(a = first$shares[1:6, 1], b = first$shares[1:6, 2], c = first$shares[1:6, 3])
consistency <- align_opinionqa_consistency(alignment)
measures$consistency_share <- consistency$share
save_table(
  data.frame(
    measure = names(measures),
    value = vapply(measures, as.double, numeric(1)),
    stringsAsFactors = FALSE
  ),
  "measures"
)
save_table(
  data.frame(
    measure = c("consistency_group", paste0("band_", 0:5)),
    text = c(consistency$group, structure_quality_bands(c(0, 0.05, 0.1, 0.15, 0.3, 0.31))),
    stringsAsFactors = FALSE
  ),
  "labels"
)

respondents <- read_table(file.path(folder, "respondents.csv"))
save_table(cells_to_long(aggregate_survey(respondents, questions$q1, weight = "weight")), "aggregated")
records <- read_records(file.path(folder, "records"))
elicited <- lapply(c("fa", "ntp"), function(mode) {
  cells_to_long(aggregate_records(records, respondents, questions$q1, mode), mode = mode)
})
save_table(do.call(rbind, elicited), "records")
cat("wrote the R tables to", output, "\n")
