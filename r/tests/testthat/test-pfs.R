test_that("paired rows carry base values and their differences", {
  survey <- random_cells(1, counts = TRUE)
  tuned <- random_cells(2)
  base <- random_cells(3)
  paired <- pfs_compare(survey, tuned, base, identity = list(question = "q"))
  alone <- pfs_score(survey, tuned)
  base_alone <- pfs_score(survey, base)
  expect_identical(paired$question[[1]], "q")
  expect_equal(paired$pfs[[1]], alone$pfs, tolerance = 1e-15)
  expect_equal(paired$base_pfs[[1]], base_alone$pfs, tolerance = 1e-15)
  expect_equal(paired$delta_pfs_vs_base[[1]], alone$pfs - base_alone$pfs, tolerance = 1e-15)
  expect_identical(paired$base_binding_component[[1]], base_alone$binding_component)
})

test_that("paired scoring uses only the cells all three share", {
  survey <- random_cells(4)
  tuned <- cells_subset(random_cells(5), sprintf("cell%02d", 0:14))
  base <- cells_subset(random_cells(6), sprintf("cell%02d", 5:19))
  expect_identical(pfs_compare(survey, tuned, base)$n_cells[[1]], 10L)
})

test_that("variants add a variant column and one row each", {
  survey <- random_cells(7, counts = TRUE)
  model <- random_cells(8)
  catalogue <- pfs_variants()
  chosen <- lapply(catalogue$name, pfs_variant)
  frame <- pfs_score_groups(survey, model, variants = chosen)
  expect_identical(frame$variant, catalogue$name)
  expect_equal(frame$n_respondents[frame$variant == "weighted_cells"], sum(survey$counts))
})

test_that("weighted variants need survey counts", {
  expect_error(pfs_score(random_cells(9), random_cells(10), pfs_variant("weighted_cells")), "respondent counts")
})

test_that("cross-question PFS is a geometric mean and components arithmetic", {
  frame <- data.frame(
    question = c("a", "b"),
    model = "m",
    group = "population",
    level = "all",
    n_cells = c(10L, 8L),
    score_accuracy = c(0.8, 0.6),
    score_adaptability = c(0.5, 0.9),
    score_structure = c(0.4, 0.1),
    pfs = c(0.64, 0.25),
    model_flat = c(FALSE, TRUE)
  )
  overall <- pfs_across_questions(frame, c("model", "group", "level"))
  expect_equal(overall$pfs, sqrt(0.64 * 0.25))
  expect_equal(overall$score_accuracy, 0.7)
  expect_identical(overall$n_cells, 8L)
  expect_identical(overall$n_questions, 2L)
  expect_true(overall$model_flat)
  expect_identical(overall$binding_component, "structure")
})

test_that("a zero PFS on one question zeroes the cross-question score", {
  frame <- data.frame(
    question = c("a", "b"),
    group = "population",
    level = "all",
    score_accuracy = c(0.8, 0.6),
    score_adaptability = c(0.5, 0.9),
    score_structure = c(0, 0.1),
    pfs = c(0, 0.25)
  )
  expect_identical(pfs_across_questions(frame, c("group", "level"))$pfs, 0)
})

test_that("replicate intervals pool the run-to-run variance", {
  frame <- data.frame(
    question = "q",
    model = c("a", "a", "a", "b", "b"),
    replicate = c(1L, 2L, 3L, 1L, 2L),
    pfs = c(0.30, 0.34, 0.32, 0.50, 0.46),
    model_flat = c(FALSE, FALSE, TRUE, FALSE, FALSE)
  )
  collapsed <- pfs_across_replicates(frame, c("question", "model"), spread = "pfs", pool_by = "question")
  expect_identical(collapsed$n_replicates, c(3L, 2L))
  expect_identical(collapsed$model_flat, c(TRUE, FALSE))
  deviations <- c(stats::sd(c(0.30, 0.34, 0.32)), stats::sd(c(0.50, 0.46)))
  freedom <- c(2, 1)
  pooled <- sqrt(sum(freedom * deviations^2) / sum(freedom))
  quantile <- stats::qt(0.975, sum(freedom))
  expect_equal(collapsed$pfs_ci, quantile * pooled / sqrt(c(3, 2)), tolerance = 1e-12)
})

test_that("a single run has no interval", {
  frame <- data.frame(model = "a", replicate = 1L, pfs = 0.3)
  expect_true(is.na(pfs_across_replicates(frame, "model", spread = "pfs")$pfs_ci))
})

test_that("the binding component skips undefined components", {
  frame <- data.frame(
    score_accuracy = c(0.9, NA, NA),
    score_adaptability = c(0.2, 0.5, NA),
    score_structure = c(0.2, NA, NA)
  )
  expect_identical(pfs_binding_component(frame), c("adaptability", "adaptability", NA))
})

test_that("the cell table labels quality bands right-closed", {
  survey <- cells_from_matrix(rbind(a = c(yes = 0.5, no = 0.5), b = c(yes = 0.5, no = 0.5)))
  model <- cells_from_matrix(rbind(a = c(yes = 0.54, no = 0.46), b = c(yes = 0.8, no = 0.2)))
  table <- pfs_score_cells(survey, model, question = "q")
  expect_identical(table$quality_band, c("very good", "very bad"))
  expect_identical(table$question, c("q", "q"))
})

test_that("results do not depend on the number of threads", {
  survey <- random_cells(11, count = 30, counts = TRUE)
  model <- random_cells(12, count = 30)
  frame <- data.frame(cell_id = survey$labels, half = rep(c("x", "y", "z"), 10))
  facets <- facets_from_frame(frame)
  one <- pfs_score_groups(survey, model, facets, threads = 1)
  four <- pfs_score_groups(survey, model, facets, threads = 4)
  expect_equal(one, four, tolerance = 1e-12)
})
