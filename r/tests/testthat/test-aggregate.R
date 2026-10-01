happiness <- function() {
  path <- write_spec(c(
    "schema_version: 1",
    "questions:",
    "  - id: happy",
    "    text: \"Are you {options}?\"",
    "    options: [Very happy, Not happy]",
    "  - id: scale",
    "    answer_style: plain",
    "    text: \"Where?\"",
    "    options: [\"0.0\", 0.5, 1]"
  ))
  read_questions(path)
}

test_that("questions keep their labels, canonical answers and tokens", {
  questions <- happiness()
  expect_identical(questions$happy$canonical, c("A. Very happy", "B. Not happy"))
  expect_identical(questions$happy$tokens, c(" A", " B"))
  expect_identical(questions$scale$labels, c("0.0", "0.5", "1"))
  expect_identical(questions$scale$positions, c(0, 1, 2))
})

test_that("survey answers become weighted cell shares with valid-answer counts", {
  question <- happiness()$happy
  respondents <- data.frame(
    cell_id = c("a", "a", "a", "b", "b"),
    happy = c("Very happy", "Not happy", NA, "Very happy", "Very happy"),
    weight = c(3, 1, 5, 1, 1)
  )
  cells <- aggregate_survey(respondents, question, weight = "weight")
  expect_identical(cells$labels, c("a", "b"))
  expect_equal(unname(cells$shares[1, ]), c(0.75, 0.25))
  expect_equal(cells$counts, c(2, 2))
  respondents$happy[[1]] <- "Ecstatic"
  expect_error(aggregate_survey(respondents, question), "is not one of")
})

test_that("records written by the elicitation aggregate into cells", {
  question <- happiness()$happy
  folder <- tempfile()
  dir.create(file.path(folder, "happy"), recursive = TRUE)
  writeLines(c(
    '{"schema_version": 3, "run": "r", "question": "happy", "mode": "fa", "prompt_id": "p1", "status": "failed", "result": null}',
    '{"schema_version": 3, "run": "r", "question": "happy", "mode": "fa", "prompt_id": "p2", "status": "ok", "result": {"answer": "B. Not happy"}}',
    '{"schema_version": 3, "run": "r", "question": "happy", "mode": "fa", "prompt_id": "p1", "status": "ok", "result": {"answer": "a. very happy"}}'
  ), file.path(folder, "happy", "fa.jsonl"))
  writeLines(c(
    '{"schema_version": 3, "run": "r", "question": "happy", "mode": "ntp", "prompt_id": "x", "status": "ok", "result": {"mass": 0.9, "shares": {"Not happy": 0.75, "Very happy": 0.25}}}'
  ), file.path(folder, "happy", "ntp.jsonl"))
  records <- read_records(folder)
  expect_identical(nrow(records), 3L)
  expect_identical(records$prompt_id[records$mode == "fa"], c("p1", "p2"))
  expect_identical(records$status[records$prompt_id == "p1"], "ok")
  respondents <- data.frame(cell_id = c("a", "b"), respondent_id = c("p1", "p2"), profile_id = "x")
  full <- aggregate_records(records, respondents, question, "fa")
  expect_equal(unname(full$shares), rbind(c(1, 0), c(0, 1)))
  next_token <- aggregate_records(records, respondents, question, "ntp")
  expect_equal(unname(next_token$shares[1, ]), c(0.25, 0.75))
  kept <- retain_cells(full, list(model = full), min_valid = 1)
  expect_identical(kept$survey$labels, c("a", "b"))
})

test_that("tables written by write_table read back with full precision", {
  path <- tempfile(fileext = ".csv")
  frame <- data.frame(cell_id = c("a,b", "c"), value = c(0.1 + 0.2, 1 / 3), flag = c(TRUE, NA))
  write_table(frame, path)
  back <- read_table(path)
  expect_identical(back$cell_id, c("a,b", "c"))
  expect_identical(back$value, frame$value)
  expect_identical(back$flag, c(TRUE, NA))
  survey <- example_toy()$survey
  cells_path <- tempfile(fileext = ".csv")
  write_cells(survey, cells_path, source = "survey")
  expect_equal(read_cells(cells_path)$toy$shares, survey$shares)
})

test_that("the Markdown report lists the population and the weakest subgroups", {
  survey <- random_cells(71, count = 12, options = 3)
  model <- random_cells(72, count = 12, options = 3)
  facets <- facets_from_frame(data.frame(cell_id = survey$labels, half = rep(c("x", "y"), 6)))
  report <- report_markdown(pfs_score_groups(survey, model, facets), worst = 2)
  expect_match(report, "## Population")
  expect_match(report, "## The 2 subgroups with the lowest PFS")
})
