machine_bias_spec <- function() {
  write_spec(c(
    "schema_version: 1",
    "families:",
    "  - name: country",
    "    levels: [Australia, Germany, Mexico, Russia, United States]",
    "  - name: wave",
    "    levels: [\"1995-1997\", \"2005-2006\", \"2017-2018\"]",
    "  - name: sex",
    "    levels: [Female, Male]",
    "labels:",
    "  pattern: >-",
    "    ^(?P<country>.+?) (?P<year>\\d{4}) (?P<sex>Male|Female|NA)",
    "    (?P<rest>.+)$",
    "  derive:",
    "    wave:",
    "      from: year",
    "      map:",
    "        \"1996\": 1995-1997",
    "        \"2018\": 2017-2018",
    "missing: [\"NA\"]"
  ))
}

test_that("a facets spec reads families off cell labels", {
  spec <- read_facets(machine_bias_spec())
  facets <- facets_from_labels(spec, c("Mexico 1996 NA <25 Low NA Single", "Australia 2018 Female 35-44 High"))
  frame <- facets_to_frame(facets)
  expect_identical(frame$cell_id, c("Australia 2018 Female 35-44 High", "Mexico 1996 NA <25 Low NA Single"))
  expect_identical(frame$wave, c("2017-2018", "1995-1997"))
  expect_identical(frame$sex, c("Female", NA))
  expect_identical(facets$families[[1]]$levels, c("Australia", "Mexico"))
})

test_that("listed levels come first and unlisted ones follow sorted", {
  frame <- data.frame(cell_id = c("a", "b", "c", "d"), age = c("old", "young", "middle", "NA"))
  facets <- facets_from_frame(frame, orders = list(age = c("young", "old")))
  expect_identical(facets$families[[1]]$levels, c("young", "old", "middle"))
  expect_true(is.na(facets$families[[1]]$assignment[[4]]))
})

test_that("respondents of one cell must share a level", {
  people <- data.frame(cell_id = c("a", "a", "b"), sex = c("F", "M", "F"))
  expect_error(facets_from_respondents(people, families = "sex"), "mixes levels")
})

test_that("subgroup rows follow level order and skip empty levels", {
  survey <- random_cells(3, count = 12, options = 3)
  model <- random_cells(4, count = 12, options = 3)
  frame <- data.frame(cell_id = survey$labels, half = rep(c("late", "early"), each = 6))
  facets <- facets_from_frame(frame, orders = list(half = c("early", "late", "never")))
  groups <- pfs_score_groups(survey, model, facets)
  expect_identical(paste(groups$group, groups$level), c("population all", "half early", "half late"))
  expect_identical(groups$n_cells, c(12L, 6L, 6L))
})
