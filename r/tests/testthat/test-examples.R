test_that("the bundled CES files score every facet of the quickstart", {
  questions <- read_questions(example_path("ces", "questions.yaml"))
  survey <- read_cells(example_path("ces", "survey_cells.csv"), questions)$ideo5
  model <- read_cells(example_path("ces", "model_cells.csv"), questions, mode = "ntp")$ideo5
  groups <- pfs_score_groups(survey, model, read_facets(example_path("ces", "facets.yaml")))
  expect_identical(unique(groups$group), c("population", "gender", "age", "race", "education"))
})
