const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

const STIRLING_THRESHOLD: f64 = 10.0;

const MAX_ITERATIONS: usize = 100_000;

const TINY: f64 = 1e-300;

const STIRLING_COEFFICIENTS: [f64; 8] = [
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360_360.0,
    1.0 / 156.0,
    -3617.0 / 122_400.0,
];

fn stirling_correction(value: f64) -> f64 {
    let inverse = 1.0 / value;
    let inverse_squared = inverse * inverse;
    let mut power = inverse;
    let mut total = 0.0;
    for coefficient in STIRLING_COEFFICIENTS {
        total += coefficient * power;
        power *= inverse_squared;
    }
    total
}

/// Natural logarithm of the gamma function for a positive argument.
pub fn ln_gamma(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        return f64::NAN;
    }
    if value.is_infinite() {
        return f64::INFINITY;
    }
    if value >= STIRLING_THRESHOLD {
        return (value - 0.5) * value.ln() - value + HALF_LN_TWO_PI + stirling_correction(value);
    }
    let mut shifted = value;
    let mut product = 1.0;
    while shifted < STIRLING_THRESHOLD {
        product *= shifted;
        shifted += 1.0;
    }
    ln_gamma(shifted) - product.ln()
}

/// Natural logarithm of the beta function, accurate when one argument is large.
pub fn ln_beta(first: f64, second: f64) -> f64 {
    if first.is_nan() || second.is_nan() || first <= 0.0 || second <= 0.0 {
        return f64::NAN;
    }
    let small = first.min(second);
    let large = first.max(second);
    let total = small + large;
    if small >= STIRLING_THRESHOLD {
        let correction =
            stirling_correction(small) + stirling_correction(large) - stirling_correction(total);
        return -0.5 * large.ln()
            + HALF_LN_TWO_PI
            + correction
            + (small - 0.5) * (small / total).ln()
            + large * (-small / total).ln_1p();
    }
    if large >= STIRLING_THRESHOLD {
        let correction = stirling_correction(large) - stirling_correction(total);
        return ln_gamma(small) + correction + small - small * total.ln()
            + (large - 0.5) * (-small / total).ln_1p();
    }
    ln_gamma(small) + ln_gamma(large) - ln_gamma(total)
}

fn beta_fraction(first: f64, second: f64, value: f64) -> f64 {
    let sum = first + second;
    let up = first + 1.0;
    let down = first - 1.0;
    let mut numerator = 1.0;
    let mut denominator = 1.0 - sum * value / up;
    if denominator.abs() < TINY {
        denominator = TINY;
    }
    denominator = 1.0 / denominator;
    let mut fraction = denominator;
    for step in 1..=MAX_ITERATIONS {
        let index = step as f64;
        let doubled = 2.0 * index;
        let even = index * (second - index) * value / ((down + doubled) * (first + doubled));
        denominator = 1.0 + even * denominator;
        if denominator.abs() < TINY {
            denominator = TINY;
        }
        numerator = 1.0 + even / numerator;
        if numerator.abs() < TINY {
            numerator = TINY;
        }
        denominator = 1.0 / denominator;
        fraction *= denominator * numerator;
        let odd = -(first + index) * (sum + index) * value / ((first + doubled) * (up + doubled));
        denominator = 1.0 + odd * denominator;
        if denominator.abs() < TINY {
            denominator = TINY;
        }
        numerator = 1.0 + odd / numerator;
        if numerator.abs() < TINY {
            numerator = TINY;
        }
        denominator = 1.0 / denominator;
        let change = denominator * numerator;
        fraction *= change;
        if (change - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    fraction
}

fn beta_lower(first: f64, second: f64, value: f64, complement: f64) -> f64 {
    let ln_value = if value > 0.5 {
        (-complement).ln_1p()
    } else {
        value.ln()
    };
    let ln_complement = if complement > 0.5 {
        (-value).ln_1p()
    } else {
        complement.ln()
    };
    let exponent = first * ln_value + second * ln_complement - ln_beta(first, second);
    exponent.exp() * beta_fraction(first, second, value) / first
}

/// Regularized incomplete beta `I_x(a, b)` given `x` and its complement `1 - x` exactly.
pub fn incomplete_beta(first: f64, second: f64, value: f64, complement: f64) -> f64 {
    if first.is_nan() || second.is_nan() || value.is_nan() || first <= 0.0 || second <= 0.0 {
        return f64::NAN;
    }
    if value <= 0.0 {
        return 0.0;
    }
    if complement <= 0.0 {
        return 1.0;
    }
    if value < (first + 1.0) / (first + second + 2.0) {
        beta_lower(first, second, value, complement)
    } else {
        1.0 - beta_lower(second, first, complement, value)
    }
}

/// Upper tail probability of Student's t distribution with `freedom` degrees of freedom.
pub fn student_t_sf(statistic: f64, freedom: f64) -> f64 {
    if statistic.is_nan() || freedom.is_nan() || freedom <= 0.0 {
        return f64::NAN;
    }
    if statistic == f64::INFINITY {
        return 0.0;
    }
    if statistic == f64::NEG_INFINITY {
        return 1.0;
    }
    if statistic == 0.0 {
        return 0.5;
    }
    let squared = statistic * statistic;
    let tail = if freedom.is_infinite() {
        f64::NAN
    } else {
        0.5 * incomplete_beta(
            freedom / 2.0,
            0.5,
            freedom / (freedom + squared),
            squared / (freedom + squared),
        )
    };
    if statistic > 0.0 { tail } else { 1.0 - tail }
}

/// Cumulative distribution function of Student's t distribution.
pub fn student_t_cdf(statistic: f64, freedom: f64) -> f64 {
    student_t_sf(-statistic, freedom)
}

fn student_t_ln_density(statistic: f64, freedom: f64) -> f64 {
    -0.5 * freedom.ln()
        - ln_beta(freedom / 2.0, 0.5)
        - (freedom + 1.0) / 2.0 * (statistic * statistic / freedom).ln_1p()
}

/// Quantile function of Student's t distribution, solved by safeguarded Newton steps.
pub fn student_t_ppf(probability: f64, freedom: f64) -> f64 {
    if probability.is_nan() || freedom.is_nan() || freedom <= 0.0 {
        return f64::NAN;
    }
    if !(0.0..=1.0).contains(&probability) {
        return f64::NAN;
    }
    if probability == 0.0 {
        return f64::NEG_INFINITY;
    }
    if probability == 1.0 {
        return f64::INFINITY;
    }
    if probability == 0.5 {
        return 0.0;
    }
    if probability < 0.5 {
        return -student_t_ppf(1.0 - probability, freedom);
    }
    let target_tail = 1.0 - probability;
    let mut low = 0.0;
    let mut high = 1.0;
    while student_t_sf(high, freedom) > target_tail {
        low = high;
        high *= 2.0;
        if high > 1e300 {
            return f64::INFINITY;
        }
    }
    let mut estimate = (low + high) / 2.0;
    for _ in 0..200 {
        let excess = target_tail - student_t_sf(estimate, freedom);
        if excess == 0.0 {
            return estimate;
        }
        if excess > 0.0 {
            high = estimate;
        } else {
            low = estimate;
        }
        let density = student_t_ln_density(estimate, freedom).exp();
        let mut next = estimate - excess / density;
        if !(next > low && next < high) || !next.is_finite() {
            next = (low + high) / 2.0;
        }
        if (next - estimate).abs() <= 4.0 * f64::EPSILON * next.abs().max(f64::MIN_POSITIVE) {
            return next;
        }
        estimate = next;
    }
    estimate
}

/// Two-sided p-value of a correlation coefficient from `count` pairs, by the t test on `count - 2` degrees of freedom.
pub fn correlation_p_value(coefficient: f64, count: usize) -> f64 {
    if coefficient.is_nan() || count < 3 {
        return f64::NAN;
    }
    if coefficient.abs() >= 1.0 {
        return 0.0;
    }
    let freedom = count as f64 - 2.0;
    let statistic = coefficient
        * (freedom / ((coefficient + 1.0) * (1.0 - coefficient)))
            .max(0.0)
            .sqrt();
    (2.0 * student_t_sf(statistic.abs(), freedom)).min(1.0)
}

fn gamma_series(shape: f64, value: f64) -> f64 {
    let mut term = 1.0 / shape;
    let mut total = term;
    let mut denominator = shape;
    for _ in 0..MAX_ITERATIONS {
        denominator += 1.0;
        term *= value / denominator;
        total += term;
        if term.abs() < total.abs() * f64::EPSILON {
            break;
        }
    }
    total * (-value + shape * value.ln() - ln_gamma(shape)).exp()
}

fn gamma_fraction(shape: f64, value: f64) -> f64 {
    let mut base = value + 1.0 - shape;
    let mut numerator = 1.0 / TINY;
    let mut denominator = 1.0 / base;
    let mut fraction = denominator;
    for step in 1..=MAX_ITERATIONS {
        let index = step as f64;
        let term = -index * (index - shape);
        base += 2.0;
        denominator = term * denominator + base;
        if denominator.abs() < TINY {
            denominator = TINY;
        }
        numerator = base + term / numerator;
        if numerator.abs() < TINY {
            numerator = TINY;
        }
        denominator = 1.0 / denominator;
        let change = denominator * numerator;
        fraction *= change;
        if (change - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    (-value + shape * value.ln() - ln_gamma(shape)).exp() * fraction
}

/// Upper regularized incomplete gamma function `Q(a, x)`.
pub fn upper_incomplete_gamma(shape: f64, value: f64) -> f64 {
    if shape.is_nan() || value.is_nan() || shape <= 0.0 || value < 0.0 {
        return f64::NAN;
    }
    if value == 0.0 {
        return 1.0;
    }
    if value < shape + 1.0 {
        1.0 - gamma_series(shape, value)
    } else {
        gamma_fraction(shape, value)
    }
}

/// Upper tail probability of the chi-square distribution.
pub fn chi_square_sf(statistic: f64, freedom: f64) -> f64 {
    if statistic.is_nan() || freedom.is_nan() || freedom <= 0.0 {
        return f64::NAN;
    }
    if statistic <= 0.0 {
        return 1.0;
    }
    upper_incomplete_gamma(freedom / 2.0, statistic / 2.0)
}
