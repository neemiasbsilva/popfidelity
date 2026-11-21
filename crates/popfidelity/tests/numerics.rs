use popfidelity::Panel;
use popfidelity::pfs::mean_answers;
use popfidelity::rank::{average_ranks, kendall_tau_b, pearson, spearman};
use popfidelity::special::{
    chi_square_sf, correlation_p_value, incomplete_beta, ln_beta, ln_gamma, student_t_ppf,
    student_t_sf,
};
use popfidelity::stats::{median, pairwise_sum, quantiles};

fn relative(found: f64, expected: f64, tolerance: f64) {
    let scale = expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        ((found - expected) / scale).abs() <= tolerance,
        "found {found:e}, expected {expected:e}"
    );
}

#[test]
fn student_t_tails_match_scipy() {
    relative(student_t_sf(2.5, 7.0), 0.020496109292876444, 1e-12);
    relative(student_t_sf(10.0, 235639.0), 7.702729076628511e-24, 1e-9);
    relative(student_t_sf(0.3, 235639.0), 0.3820887101254614, 1e-12);
    relative(student_t_sf(1.959966356814107, 1e6), 0.025, 1e-9);
    relative(student_t_sf(3.0, 1e6), 0.0013499312707108985, 1e-10);
    relative(student_t_sf(40.0, 3.0), 1.7190340394579253e-05, 1e-11);
}

#[test]
fn student_t_quantiles_match_scipy() {
    relative(student_t_ppf(0.975, 2.0), 4.302652729749462, 1e-13);
    relative(student_t_ppf(0.975, 4.0), 2.7764451051977934, 1e-13);
    relative(student_t_ppf(0.975, 48.0), 2.010634757624232, 1e-13);
    relative(student_t_ppf(0.995, 1.5), 17.820310514462797, 1e-12);
    relative(student_t_ppf(0.975, 1e6), 1.959966356814107, 1e-10);
    relative(student_t_ppf(0.025, 4.0), -2.7764451051977934, 1e-13);
}

#[test]
fn beta_and_gamma_functions_match_scipy() {
    relative(
        incomplete_beta(2.5, 3.5, 0.3, 0.7),
        0.2967529892956663,
        1e-13,
    );
    relative(
        incomplete_beta(117819.5, 0.5, 0.9999, 0.0001),
        1.2076252124815166e-06,
        1e-10,
    );
    relative(
        incomplete_beta(0.5, 0.5, 0.01, 0.99),
        0.06376856085851985,
        1e-13,
    );
    relative(ln_gamma(0.5), 0.5723649429247, 1e-13);
    relative(ln_gamma(3.7), 1.428072326665388, 1e-13);
    relative(ln_gamma(123.4), 469.3360974421906, 1e-14);
    relative(ln_beta(117819.5, 0.5), -5.266_088_531_782_882, 1e-14);
    relative(ln_beta(30.0, 45.0), -50.99860397966198, 1e-13);
    relative(ln_beta(2.0, 3.0), -2.4849066497880004, 1e-13);
    relative(chi_square_sf(3.84, 1.0), 0.050043521248705085, 1e-12);
    relative(chi_square_sf(25.0, 12.0), 0.014822874597441575, 1e-12);
    relative(chi_square_sf(0.5, 4.0), 0.9735009788392561, 1e-12);
}

#[test]
fn correlations_match_scipy_with_ties() {
    let first = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 8.0];
    let second = [2.0, 1.0, 4.0, 4.0, 3.0, 9.0, 9.0, 1.0];
    relative(kendall_tau_b(&first, &second), 0.16329931618554522, 1e-14);
    relative(spearman(&first, &second), 0.16251269680042568, 1e-14);
    relative(
        correlation_p_value(spearman(&first, &second), 8),
        0.7006112126951287,
        1e-12,
    );
    relative(pearson(&first, &second), 0.1760263058252139, 1e-14);
    relative(
        correlation_p_value(pearson(&first, &second), 8),
        0.676705077548512,
        1e-12,
    );
    assert_eq!(
        average_ranks(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0]),
        vec![4.0, 1.5, 5.0, 1.5, 6.5, 9.0, 3.0, 8.0, 6.5]
    );
    assert!(spearman(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan());
    assert!(kendall_tau_b(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan());
}

#[test]
fn quantiles_interpolate_like_numpy() {
    let values = [0.3, 0.1, 0.25, 0.9, 0.4];
    let found = quantiles(&values, &[0.1, 0.25, 0.5, 0.75, 0.9]);
    for (value, expected) in found.iter().zip([0.16, 0.25, 0.3, 0.4, 0.7]) {
        relative(*value, expected, 1e-14);
    }
    assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
}

#[test]
fn sums_associate_like_numpy() {
    let cases = [
        (7, 1.328968253968254),
        (10, 1.6032106782106779),
        (101, 3.7167911671713347),
        (300, 4.789297397713862),
    ];
    for (count, expected) in cases {
        let values: Vec<f64> = (0..count).map(|index| 1.0 / (index as f64 + 3.0)).collect();
        assert_eq!(pairwise_sum(&values), expected, "{count} values");
    }
}

#[test]
fn equal_mean_answers_differ_in_the_last_bit_as_numpy_has_them() {
    let counts = [
        [0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    ];
    let shares: Vec<f64> = counts.iter().flatten().map(|count| count / 6.0).collect();
    let cells = Panel::new(shares, 2, 10).expect("two cells over ten options");
    assert_eq!(mean_answers(&cells), vec![0.5000000000000001, 0.5]);
}
