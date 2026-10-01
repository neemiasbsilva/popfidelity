test_that("long tables become cells in label order with the given option order", {
  frame <- data.frame(
    cell_id = c("b", "b", "a", "a"),
    question = "q",
    option = c("no", "yes", "yes", "no"),
    share = c(0.7, 0.3, 0.6, 0.4),
    n = c(10, 10, 20, NA)
  )
  cells <- cells_from_long(frame, question = "q", options = c("yes", "no"))
  expect_identical(cells$labels, c("a", "b"))
  expect_identical(cells$options, c("yes", "no"))
  expect_equal(unname(cells$shares[1, ]), c(0.6, 0.4))
  expect_equal(cells$counts, c(20, 10))
  long <- cells_to_long(cells, source = "survey")
  expect_identical(names(long), c("cell_id", "question", "option", "share", "n", "source"))
  expect_equal(cells_from_long(long)$shares, cells$shares)
})

test_that("labels sort by code point, as Python sorts them", {
  frame <- data.frame(cell_id = c("b", "B", "a"), option = "x", share = 1)
  frame <- rbind(frame, transform(frame, option = "y", share = 0))
  expect_identical(cells_from_long(frame)$labels, c("B", "a", "b"))
})

test_that("invalid cells raise", {
  shares <- rbind(a = c(x = 0.5, y = 0.4))
  expect_error(cells_from_matrix(shares), "sums to")
  expect_error(cells_from_matrix(rbind(a = c(x = 1))), "at least two options")
  frame <- data.frame(cell_id = "a", option = c("x", "x"), share = c(0.5, 0.5))
  expect_error(cells_from_long(frame), "same option twice")
  expect_error(cells_from_long(data.frame(cell_id = "a", option = "z", share = 1), options = c("x", "y")), "not in the question")
})

test_that("alignment keeps the common cells and requires the same options", {
  first <- random_cells(1, count = 6)
  second <- cells_subset(random_cells(2, count = 6), c("cell04", "cell01", "cell02"))
  aligned <- cells_align(first, second)
  expect_identical(aligned[[1]]$labels, c("cell01", "cell02", "cell04"))
  expect_identical(aligned[[2]]$labels, c("cell01", "cell02", "cell04"))
  expect_error(cells_align(first, random_cells(3, options = 3)), "options differ")
})
