krippendorff_example <- rbind(
  c(1, 2, 3, 3, 2, 1, 4, 1, 2, NA, NA, NA),
  c(1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NA, 3),
  c(NA, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NA),
  c(1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NA)
)

ratings <- rbind(
  c(9, 2, 5, 8), c(6, 1, 3, 2), c(8, 4, 6, 8), c(7, 1, 2, 6), c(10, 5, 6, 9), c(6, 2, 4, 7)
)

test_that("Krippendorff's alpha matches the reference example", {
  expected <- c(
    nominal = 0.743421052631579, ordinal = 0.8153875037548814,
    interval = 0.8491071428571428, ratio = 0.7974027747116121
  )
  for (level in names(expected)) {
    expect_equal(reliability_krippendorff_alpha(t(krippendorff_example), level), expected[[level]], tolerance = 1e-12)
  }
})

test_that("Fleiss' kappa matches the textbook table", {
  table <- rbind(
    c(0, 0, 0, 0, 14), c(0, 2, 6, 4, 2), c(0, 0, 3, 5, 6), c(0, 3, 9, 2, 0), c(2, 2, 8, 1, 1),
    c(7, 7, 0, 0, 0), c(3, 2, 6, 3, 0), c(2, 5, 3, 2, 2), c(6, 5, 2, 1, 0), c(0, 2, 2, 3, 7)
  )
  expect_equal(reliability_fleiss_kappa(table), 0.20993070442195522, tolerance = 1e-12)
})

test_that("intraclass correlations match Shrout and Fleiss", {
  expected <- list(
    list("oneway", FALSE, 0.1657417684054755),
    list("agreement", FALSE, 0.28976377952755916),
    list("consistency", FALSE, 0.7148407148407154),
    list("oneway", TRUE, 0.44279713367926876),
    list("agreement", TRUE, 0.6200505475989893),
    list("consistency", TRUE, 0.9093155423770697)
  )
  for (case in expected) {
    expect_equal(reliability_icc(ratings, case[[1]], average = case[[2]]), case[[3]], tolerance = 1e-12)
  }
})

test_that("Cronbach's alpha, Spearman-Brown, noise to signal and mismatch rate", {
  scores <- rbind(c(3, 4, 3, 5), c(2, 2, 3, 3), c(4, 5, 4, 5), c(1, 2, 2, 1), c(3, 3, 4, 4), c(5, 4, 5, 5))
  expect_equal(reliability_cronbach_alpha(scores), 0.9413919413919413, tolerance = 1e-12)
  expect_equal(reliability_spearman_brown(0.5), 2 / 3)
  expect_equal(reliability_noise_to_signal(0.1, 0.2, 0.15), 2)
  expect_true(is.na(reliability_noise_to_signal(0.1, 0.2, 0)))
  expect_equal(reliability_mismatch_rate(c(0, 1, 2, NA), c(0, 2, 2, 1)), 1 / 3)
})
