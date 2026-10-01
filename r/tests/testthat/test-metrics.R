test_that("distances match their definitions", {
  p <- c(0.1, 0.2, 0.3, 0.4)
  q <- c(0.4, 0.3, 0.2, 0.1)
  expect_equal(metric_distance(p, q, "nemd"), sum(abs(cumsum(p - q))[-4]) / 3, tolerance = 1e-15)
  expect_equal(metric_distance(p, q, "emd"), sum(abs(cumsum(p - q))[-4]), tolerance = 1e-15)
  expect_equal(metric_distance(p, q, "total_variation"), sum(abs(p - q)) / 2, tolerance = 1e-15)
  expect_equal(metric_distance(p, q, "hellinger"), sqrt(1 - sum(sqrt(p * q))), tolerance = 1e-12)
  expect_equal(metric_distance(p, q, "kl", base = exp(1), epsilon = 0), sum(p * log(p / q)), tolerance = 1e-12)
  middle <- (p + q) / 2
  divergence <- (sum(p * log2(p / middle)) + sum(q * log2(q / middle))) / 2
  expect_equal(metric_distance(p, q, "js_divergence"), divergence, tolerance = 1e-12)
  expect_equal(metric_distance(p, q, "js_distance"), sqrt(divergence), tolerance = 1e-12)
  expect_equal(metric_distance(p, q, "kolmogorov_smirnov"), max(abs(cumsum(p - q))), tolerance = 1e-15)
})

test_that("one-row inputs broadcast against many rows", {
  many <- rbind(c(0.5, 0.5), c(1, 0), c(0, 1))
  expect_equal(metric_distance(c(0.5, 0.5), many, "total_variation"), c(0, 0.5, 0.5))
})

test_that("pairwise distances follow the order of dist() and square up", {
  cells <- random_cells(21, count = 5)
  condensed <- metric_pairwise(cells)
  square <- metric_pairwise(cells, form = "square")
  expect_length(condensed, 10)
  expect_equal(square[2, 1], metric_distance(cells$shares[1, ], cells$shares[2, ]), tolerance = 1e-15)
  expect_equal(square[5, 4], condensed[[10]], tolerance = 1e-15)
  expect_equal(square, t(square))
  expect_identical(rownames(square), cells$labels)
})

test_that("row summaries match their definitions", {
  rows <- rbind(c(0.25, 0.25, 0.5), c(1, 0, 0))
  entropy <- c(-sum(c(0.25, 0.25, 0.5) * log2(c(0.25, 0.25, 0.5))), 0)
  expect_equal(metric_entropy(rows), entropy, tolerance = 1e-15)
  expect_equal(metric_normalised_entropy(rows), entropy * log(2) / log(3), tolerance = 1e-12)
  expect_equal(metric_effective_categories(rows), exp(entropy * log(2)), tolerance = 1e-12)
  expect_equal(metric_collision(rows), c(0.375, 1), tolerance = 1e-15)
  expect_equal(metric_modal_concentration(rows), c(0.5, 1))
})

test_that("every R name in the registry is an exported function", {
  registry <- metric_registry()
  exported <- getNamespaceExports("popfidelity")
  names <- registry$r[nzchar(registry$r)]
  called <- regmatches(names, regexpr("[a-z][a-z0-9_]*(?=\\s*(\\(|$))", names, perl = TRUE))
  expect_length(called, length(names))
  expect_true(all(called %in% exported), info = paste(setdiff(called, exported), collapse = ", "))
  metrics <- regmatches(names, regexpr("(?<=metric = ')[a-z_]+", names, perl = TRUE))
  expect_true(all(metrics %in% metric_names()))
})

test_that("the registry carries references for every measure", {
  registry <- metric_registry()
  expect_gt(nrow(registry), 100)
  expect_true(all(nzchar(registry$id)))
  expect_false(anyDuplicated(registry$id) > 0)
  expect_true(all(registry$tier %in% c("1", "2", "3", "R")))
  expect_gt(nrow(metric_benchmarks()), 10)
})
