test_that("the paper toy models share accuracy and centre but not fidelity", {
  toy <- example_toy()
  tied <- pfs_variant(round_pairs = 10)
  expected <- list(
    M1 = list(adaptability = 0.5, structure = 1, fidelity = 0.4^(1 / 3), binding = "adaptability"),
    M2 = list(adaptability = 1, structure = 1, fidelity = 0.8^(1 / 3), binding = "accuracy"),
    M3 = list(adaptability = 1, structure = 0, fidelity = 0, binding = "structure")
  )
  for (name in names(expected)) {
    found <- pfs_score(toy$survey, toy[[name]], tied)
    expect_equal(found$e_mean_nemd, 0.2, tolerance = 1e-12)
    expect_equal(found$score_accuracy, 0.8, tolerance = 1e-12)
    expect_equal(found$score_center, 0.8, tolerance = 1e-12)
    expect_equal(found$score_adaptability, expected[[name]]$adaptability, tolerance = 1e-12)
    expect_equal(found$rho_structure, expected[[name]]$structure, tolerance = 1e-12)
    expect_equal(found$pfs, expected[[name]]$fidelity, tolerance = 1e-12)
    expect_identical(found$binding_component, expected[[name]]$binding)
  }
})

test_that("the reported toy values round to the appendix", {
  toy <- example_toy()
  tied <- pfs_variant(round_pairs = 10)
  expect_identical(sprintf("%.2f", pfs_score(toy$survey, toy$M1, tied)$pfs), "0.74")
  expect_identical(sprintf("%.2f", pfs_score(toy$survey, toy$M2, tied)$pfs), "0.93")
})

test_that("the bundled example files reproduce the stored scores", {
  questions <- read_questions(example_path("toy", "questions.yaml"))
  survey <- read_cells(example_path("toy", "survey_cells.csv"), questions)
  models <- read_table(example_path("toy", "model_cells.csv"))
  expected <- read_table(example_path("toy", "population.csv"))
  tied <- pfs_variant(round_pairs = 10)
  for (row in seq_len(nrow(expected))) {
    question <- expected$question[[row]]
    block <- models[models$source == expected$source[[row]], ]
    model <- cells_from_long(block, question = question, options = questions[[question]]$labels)
    found <- pfs_score(survey[[question]], model, tied)
    for (column in c("e_mean_nemd", "score_accuracy", "score_adaptability", "score_structure", "pfs")) {
      expect_equal(found[[column]], expected[[column]][[row]], tolerance = 1e-12)
    }
    expect_identical(found$binding_component, expected$binding_component[[row]])
    for (column in c("rho_structure", "rho_orientation")) {
      if (is.na(expected[[column]][[row]])) {
        expect_true(is.na(found[[column]]))
      } else {
        expect_equal(found[[column]], expected[[column]][[row]], tolerance = 1e-12)
      }
    }
  }
})

test_that("rounding the pairwise distances restores the toy ties", {
  toy <- example_toy()
  rounded <- pfs_score(toy$survey, toy$M2, pfs_variant(round_pairs = 10))
  expect_equal(rounded$rho_structure, 1, tolerance = 1e-12)
})
