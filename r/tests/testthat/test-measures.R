test_that("OpinionQA alignment is one minus the normalised Wasserstein distance", {
  human <- c(0.1, 0.2, 0.3, 0.4)
  model <- c(0.4, 0.3, 0.2, 0.1)
  expect_equal(align_opinionqa_alignment(human, model), 1 - sum(abs(cumsum(human - model))) / 3, tolerance = 1e-15)
  expect_equal(align_opinionqa_representativeness(list(list(human, model), list(human, human))),
    mean(c(1 - sum(abs(cumsum(human - model))) / 3, 1)),
    tolerance = 1e-15
  )
  steered <- rbind(model, human)
  expect_equal(align_opinionqa_steerability(list(human), list(steered)), 1)
  table <- data.frame(liberal = c(0.9, 0.8, 0.7), conservative = c(0.8, 0.9, 0.6))
  expect_identical(align_opinionqa_consistency(table), list(group = "liberal", share = 2 / 3))
})

test_that("Meister and SimBench scores use their uniform baselines", {
  human <- rbind(c(0.7, 0.2, 0.1), c(0.2, 0.2, 0.6))
  model <- rbind(c(0.6, 0.3, 0.1), c(0.3, 0.3, 0.4))
  meister <- align_meister(human, model)
  expect_equal(meister$total_variation, mean(c(0.1, 0.2)), tolerance = 1e-15)
  uniform <- c(sum(abs(c(0.7, 0.2, 0.1) - 1 / 3)) / 2, sum(abs(c(0.2, 0.2, 0.6) - 1 / 3)) / 2)
  expect_equal(meister$uniform_baseline, mean(uniform), tolerance = 1e-15)
  expect_equal(align_simbench(human, model), 100 * (1 - 0.15 / mean(uniform)), tolerance = 1e-12)
  curve <- align_threshold_curve(c(0.04, 0.12, 0.5))
  expect_identical(nrow(curve), 21L)
  expect_equal(curve$share_within[curve$threshold == 0.15], 2 / 3)
  expect_equal(align_a_bias(c(0.5, 0.25, 0.25)), 0.5 - 1 / 3)
})

test_that("dispersion summaries see a collapsed model", {
  survey <- random_cells(31, count = 12, options = 5, counts = TRUE)
  centre <- colMeans(survey$shares)
  collapsed <- cells_from_matrix(
    matrix(centre, nrow = 12, ncol = 5, byrow = TRUE, dimnames = dimnames(survey$shares)),
    counts = survey$counts
  )
  expect_equal(dispersion_sd_ratio(survey, survey), 1, tolerance = 1e-12)
  expect_equal(dispersion_sd_ratio(survey, survey, within = TRUE), 1, tolerance = 1e-12)
  ratios <- dispersion_diversity_ratios(survey, survey)
  expect_equal(unlist(ratios), c(entropy_ratio = 1, effective_categories_ratio = 1, collision_ratio = 1))
  modal <- dispersion_modal_collapse(survey, collapsed)
  expect_identical(modal$cell_id, survey$labels)
  support <- dispersion_support_collapse(survey, collapsed)
  expect_true(all(support$collapsed_options == 0L))
  stereotyping <- dispersion_stereotyping(survey, collapsed)
  expect_equal(stereotyping$eta_squared_model, 0, tolerance = 1e-12)
  association <- dispersion_association(survey)
  expect_true(association$p_value >= 0 && association$p_value <= 1)
  variance <- dispersion_normalised_variance(survey)
  expect_length(variance, 12)
})

test_that("the gap-inflation factor compares the high-end gaps between levels", {
  survey <- cells_from_matrix(rbind(a = c(x = 0.6, y = 0.4), b = c(x = 0.4, y = 0.6)))
  model <- cells_from_matrix(rbind(a = c(x = 0.8, y = 0.2), b = c(x = 0.2, y = 0.8)))
  facets <- facets_from_frame(data.frame(cell_id = c("a", "b"), side = c("left", "right")))
  gap <- dispersion_gap_inflation(survey, model, facets, "side", from_option = 2)
  expect_equal(gap$survey_gap, 0.2, tolerance = 1e-15)
  expect_equal(gap$model_gap, 0.6, tolerance = 1e-15)
  expect_equal(gap$gap_inflation, 3, tolerance = 1e-12)
})

test_that("the Mantel test detects a shared structure and its p-value is a permutation share", {
  survey <- random_cells(41, count = 15)
  shrunk <- cells_from_matrix(
    sweep(survey$shares, 2, colMeans(survey$shares)) * 0.5 +
      matrix(colMeans(survey$shares), 15, 4, byrow = TRUE, dimnames = dimnames(survey$shares))
  )
  result <- structure_test(survey, shrunk, permutations = 199, seed = 3)
  expect_equal(result$statistic, 1, tolerance = 1e-12)
  expect_equal(result$p_value, 1 / 200)
  expect_identical(result$permutations, 199L)
  correlation <- structure_correlation(1:10, (1:10)^2, "pearson")
  expect_equal(correlation$statistic, stats::cor(1:10, (1:10)^2), tolerance = 1e-12)
  expect_equal(correlation$p_value, stats::cor.test(1:10, (1:10)^2)$p.value, tolerance = 1e-9)
  expect_equal(structure_correlation(c(1, 2, 3, 4), c(1, 3, 2, 4), "kendall")$statistic, 2 / 3, tolerance = 1e-12)
  table <- structure_quality_table(survey, shrunk)
  expect_equal(sum(table$percent), 100)
})

test_that("null baselines score as the paper describes", {
  survey <- random_cells(51, count = 10)
  centre <- pfs_score(survey, baseline_survey_center(survey))
  expect_equal(centre$score_center, 1, tolerance = 1e-12)
  expect_identical(centre$pfs, 0)
  nulls <- baseline_null_scores(survey)
  expect_identical(nulls$baseline, c("survey_center", "uniform", "majority", "permute_cells", "leave_one_out"))
  expect_equal(baseline_above_null(0.75, 0.5), 0.5)
})

test_that("bootstrap and permutation draws are reproducible and thread-independent", {
  survey <- random_cells(61, count = 25, counts = TRUE)
  model <- random_cells(62, count = 25)
  one <- uncertainty_bootstrap(survey, model, draws = 50, seed = 9, threads = 1)
  many <- uncertainty_bootstrap(survey, model, draws = 50, seed = 9, threads = 3)
  expect_identical(one, many)
  expect_true(all(one$ci_low <= one$ci_high, na.rm = TRUE))
  null <- uncertainty_permutation_null(survey, model, draws = 49, seed = 9)
  expect_true(all(null$p_value > 0 & null$p_value <= 1))
  interval <- uncertainty_mean_interval(c(0.3, 0.34, 0.32))
  expect_equal(interval$half_width, stats::qt(0.975, 2) * stats::sd(c(0.3, 0.34, 0.32)) / sqrt(3), tolerance = 1e-12)
  expect_equal(uncertainty_t_quantile(0.975, 7), stats::qt(0.975, 7), tolerance = 1e-12)
})
