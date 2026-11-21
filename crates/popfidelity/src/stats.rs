/// Neumaier-compensated sum.
pub fn sum(values: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut compensation = 0.0;
    for &value in values {
        let next = total + value;
        if total.abs() >= value.abs() {
            compensation += (total - next) + value;
        } else {
            compensation += (value - next) + total;
        }
        total = next;
    }
    total + compensation
}

/// Sum in NumPy's order: one pass below eight values, eight running totals per block of up to 128, halves beyond. Sums that are ranked then break ties as the paper's NumPy code does.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    const TOTALS: usize = 8;
    const BLOCK: usize = 128;
    let count = values.len();
    if count < TOTALS {
        let mut total = 0.0;
        for &value in values {
            total += value;
        }
        return total;
    }
    if count > BLOCK {
        let half = count / 2;
        let split = half - half % TOTALS;
        return pairwise_sum(&values[..split]) + pairwise_sum(&values[split..]);
    }
    let mut totals = [0.0; TOTALS];
    totals.copy_from_slice(&values[..TOTALS]);
    let whole = count - count % TOTALS;
    for block in values[TOTALS..whole].chunks_exact(TOTALS) {
        for (total, value) in totals.iter_mut().zip(block) {
            *total += value;
        }
    }
    let mut total = ((totals[0] + totals[1]) + (totals[2] + totals[3]))
        + ((totals[4] + totals[5]) + (totals[6] + totals[7]));
    for &value in &values[whole..] {
        total += value;
    }
    total
}

/// Arithmetic mean; NaN for an empty slice or any NaN value.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    sum(values) / values.len() as f64
}

/// Variance with `ddof` delta degrees of freedom; NaN when too few values.
pub fn variance(values: &[f64], ddof: usize) -> f64 {
    if values.len() <= ddof {
        return f64::NAN;
    }
    let centre = mean(values);
    let deviations: Vec<f64> = values
        .iter()
        .map(|value| (value - centre).powi(2))
        .collect();
    sum(&deviations) / (values.len() - ddof) as f64
}

/// Standard deviation with `ddof` delta degrees of freedom.
pub fn standard_deviation(values: &[f64], ddof: usize) -> f64 {
    variance(values, ddof).sqrt()
}

pub(crate) fn sorted(values: &[f64]) -> Option<Vec<f64>> {
    if values.iter().any(|value| value.is_nan()) {
        return None;
    }
    let mut copy = values.to_vec();
    copy.sort_by(f64::total_cmp);
    Some(copy)
}

/// Median as numpy computes it: the mean of the two middle values for an even count.
pub fn median(values: &[f64]) -> f64 {
    match sorted(values) {
        Some(ordered) if !ordered.is_empty() => median_sorted(&ordered),
        _ => f64::NAN,
    }
}

pub(crate) fn median_sorted(ordered: &[f64]) -> f64 {
    let count = ordered.len();
    if count % 2 == 1 {
        ordered[count / 2]
    } else {
        (ordered[count / 2 - 1] + ordered[count / 2]) / 2.0
    }
}

/// Quantile by linear interpolation between order statistics, numpy's default method.
pub fn quantile(values: &[f64], probability: f64) -> f64 {
    match sorted(values) {
        Some(ordered) if !ordered.is_empty() => quantile_sorted(&ordered, probability),
        _ => f64::NAN,
    }
}

/// Several quantiles of the same values, sorting once.
pub fn quantiles(values: &[f64], probabilities: &[f64]) -> Vec<f64> {
    match sorted(values) {
        Some(ordered) if !ordered.is_empty() => probabilities
            .iter()
            .map(|&probability| quantile_sorted(&ordered, probability))
            .collect(),
        _ => vec![f64::NAN; probabilities.len()],
    }
}

pub(crate) fn quantile_sorted(ordered: &[f64], probability: f64) -> f64 {
    let count = ordered.len();
    if count == 1 {
        return ordered[0];
    }
    let position = (count - 1) as f64 * probability;
    if position <= 0.0 {
        return ordered[0];
    }
    if position >= (count - 1) as f64 {
        return ordered[count - 1];
    }
    let lower = position.floor();
    let gamma = position - lower;
    let below = ordered[lower as usize];
    let above = ordered[lower as usize + 1];
    lerp(below, above, gamma)
}

fn lerp(start: f64, end: f64, fraction: f64) -> f64 {
    let difference = end - start;
    if fraction >= 0.5 {
        end - difference * (1.0 - fraction)
    } else {
        start + difference * fraction
    }
}

/// Range of the values (maximum minus minimum); NaN when empty or any NaN.
pub fn ptp(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for &value in values {
        low = low.min(value);
        high = high.max(value);
    }
    high - low
}

/// Clamps to `[low, high]`, keeping NaN.
pub fn clip(value: f64, low: f64, high: f64) -> f64 {
    if value.is_nan() {
        value
    } else {
        value.clamp(low, high)
    }
}

/// Geometric mean: NaN if empty or any part is NaN, zero if any part is zero or negative.
pub fn geometric_mean(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    if values.iter().any(|&value| value <= 0.0) {
        return 0.0;
    }
    let logarithms: Vec<f64> = values.iter().map(|value| value.ln()).collect();
    let mut total = 0.0;
    for value in &logarithms {
        total += value;
    }
    (total / values.len() as f64).exp()
}

/// Geometric mean whose last part keeps its sign: odd and continuous through zero.
pub fn signed_geometric_mean(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let (signed, positive) = values.split_last().expect("checked non-empty");
    if positive.iter().any(|&value| value <= 0.0) || *signed == 0.0 {
        return 0.0;
    }
    let mut parts = positive.to_vec();
    parts.push(signed.abs());
    signed.signum() * geometric_mean(&parts)
}

/// Arithmetic mean of score parts: NaN if empty or any part is NaN.
pub fn arithmetic_mean(values: &[f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let mut total = 0.0;
    for value in values {
        total += value;
    }
    total / values.len() as f64
}

/// Percentile interval over finite draws by linear interpolation, numpy's `nanpercentile`.
pub fn percentile_interval(draws: &[f64], confidence: f64) -> (f64, f64) {
    let finite: Vec<f64> = draws
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let tail = (1.0 - confidence) / 2.0;
    let bounds = quantiles(&finite, &[tail, 1.0 - tail]);
    (bounds[0], bounds[1])
}
