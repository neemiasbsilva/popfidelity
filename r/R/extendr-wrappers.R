#' @usage NULL
#' @useDynLib popfidelity, .registration = TRUE
NULL

rs_score_groups <- function(survey, model, rows, options, counts, family_names, family_levels, family_codes, variant_names, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, threads) .Call(wrap__rs_score_groups, survey, model, rows, options, counts, family_names, family_levels, family_codes, variant_names, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, threads)

rs_compare <- function(survey, tuned, base, rows, options, counts, family_names, family_levels, family_codes, variant_names, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, threads) .Call(wrap__rs_compare, survey, tuned, base, rows, options, counts, family_names, family_levels, family_codes, variant_names, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, threads)

rs_cell_errors <- function(survey, model, rows, options) .Call(wrap__rs_cell_errors, survey, model, rows, options)

rs_quality_bands <- function(errors) .Call(wrap__rs_quality_bands, errors)

rs_variant_catalogue <- function() .Call(wrap__rs_variant_catalogue)

rs_distance <- function(name, reference, reference_rows, compared, compared_rows, options, epsilon, base, bandwidth, positions) .Call(wrap__rs_distance, name, reference, reference_rows, compared, compared_rows, options, epsilon, base, bandwidth, positions)

rs_pairwise <- function(name, cells, rows, options, epsilon, base, bandwidth, positions) .Call(wrap__rs_pairwise, name, cells, rows, options, epsilon, base, bandwidth, positions)

rs_metric_names <- function() .Call(wrap__rs_metric_names)

rs_rowwise_summary <- function(summary, cells, rows, options, base) .Call(wrap__rs_rowwise_summary, summary, cells, rows, options, base)

rs_correlation <- function(method, first, second) .Call(wrap__rs_correlation, method, first, second)

rs_student_t_ppf <- function(probability, freedom) .Call(wrap__rs_student_t_ppf, probability, freedom)

rs_pooled_t_interval <- function(deviations, runs, confidence) .Call(wrap__rs_pooled_t_interval, deviations, runs, confidence)

rs_mean_interval <- function(values, confidence) .Call(wrap__rs_mean_interval, values, confidence)

rs_baseline <- function(kind, cells, rows, options, seed) .Call(wrap__rs_baseline, kind, cells, rows, options, seed)

rs_above_null <- function(score, null) .Call(wrap__rs_above_null, score, null)

rs_steerability <- function(reference, steered, rows, positions) .Call(wrap__rs_steerability, reference, steered, rows, positions)

rs_consistency <- function(alignment, rows, columns) .Call(wrap__rs_consistency, alignment, rows, columns)

rs_reference_baseline <- function(kind, cells, rows, options) .Call(wrap__rs_reference_baseline, kind, cells, rows, options)

rs_simbench_score <- function(model_tvd, uniform_tvd, per_item) .Call(wrap__rs_simbench_score, model_tvd, uniform_tvd, per_item)

rs_resampling_floor <- function(reference, respondents, draws, seed) .Call(wrap__rs_resampling_floor, reference, respondents, draws, seed)

rs_threshold_curve <- function(distances, thresholds) .Call(wrap__rs_threshold_curve, distances, thresholds)

rs_normalised_variance <- function(cells, rows, options, positions) .Call(wrap__rs_normalised_variance, cells, rows, options, positions)

rs_gap_inflation <- function(survey, model, rows, options, from_option) .Call(wrap__rs_gap_inflation, survey, model, rows, options, from_option)

rs_support_collapse <- function(survey, model, rows, options, threshold) .Call(wrap__rs_support_collapse, survey, model, rows, options, threshold)

rs_eta_squared <- function(cells, rows, options, counts, positions) .Call(wrap__rs_eta_squared, cells, rows, options, counts, positions)

rs_association <- function(cells, rows, options, counts) .Call(wrap__rs_association, cells, rows, options, counts)

rs_mantel <- function(first, second, method, permutations, alternative, seed, threads) .Call(wrap__rs_mantel, first, second, method, permutations, alternative, seed, threads)

rs_resampled_scores <- function(kind, survey, model, rows, options, counts, variant_name, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, draws, seed, threads) .Call(wrap__rs_resampled_scores, kind, survey, model, rows, options, counts, variant_name, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs, draws, seed, threads)

rs_icc <- function(ratings, rows, columns, model, average) .Call(wrap__rs_icc, ratings, rows, columns, model, average)

rs_cronbach_alpha <- function(scores, rows, columns) .Call(wrap__rs_cronbach_alpha, scores, rows, columns)

rs_spearman_brown <- function(reliability, factor) .Call(wrap__rs_spearman_brown, reliability, factor)

rs_krippendorff_alpha <- function(data, rows, columns, level) .Call(wrap__rs_krippendorff_alpha, data, rows, columns, level)

rs_fleiss_kappa <- function(counts, rows, columns) .Call(wrap__rs_fleiss_kappa, counts, rows, columns)

rs_noise_to_signal <- function(seed_sd, prompt_sd, signal_sd) .Call(wrap__rs_noise_to_signal, seed_sd, prompt_sd, signal_sd)

rs_mismatch_rate <- function(first, second) .Call(wrap__rs_mismatch_rate, first, second)

rs_metric_registry <- function() .Call(wrap__rs_metric_registry)

rs_benchmark_registry <- function() .Call(wrap__rs_benchmark_registry)

rs_version <- function() .Call(wrap__rs_version)

