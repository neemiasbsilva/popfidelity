use std::cmp::Ordering;

/// Ranks starting at one, ties sharing their average rank, as `scipy.stats.rankdata` computes them.
pub fn average_ranks(values: &[f64]) -> Vec<f64> {
    let count = values.len();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&left, &right| values[left].total_cmp(&values[right]));
    let mut ranks = vec![0.0; count];
    let mut start = 0;
    while start < count {
        let mut end = start + 1;
        while end < count && values[order[end]] == values[order[start]] {
            end += 1;
        }
        let shared = (start + end + 1) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = shared;
        }
        start = end;
    }
    ranks
}

fn centred(values: &[f64]) -> Vec<f64> {
    let mut total = 0.0;
    for value in values {
        total += value;
    }
    let centre = total / values.len() as f64;
    values.iter().map(|value| value - centre).collect()
}

/// Pearson correlation; NaN with fewer than two pairs or a constant side.
pub fn pearson(first: &[f64], second: &[f64]) -> f64 {
    if first.len() != second.len() || first.len() < 2 {
        return f64::NAN;
    }
    let left = centred(first);
    let right = centred(second);
    let mut cross = 0.0;
    let mut left_square = 0.0;
    let mut right_square = 0.0;
    for (&a, &b) in left.iter().zip(&right) {
        cross += a * b;
        left_square += a * a;
        right_square += b * b;
    }
    if left_square == 0.0 || right_square == 0.0 {
        return f64::NAN;
    }
    (cross / left_square.sqrt() / right_square.sqrt()).clamp(-1.0, 1.0)
}

/// Spearman correlation: Pearson on average ranks.
pub fn spearman(first: &[f64], second: &[f64]) -> f64 {
    if first.len() != second.len() || first.len() < 2 {
        return f64::NAN;
    }
    pearson(&average_ranks(first), &average_ranks(second))
}

fn dense_ranks_in_order(values: &[f64], order: &[usize]) -> Vec<usize> {
    let mut ranks = Vec::with_capacity(order.len());
    let mut current = 0;
    for (position, &index) in order.iter().enumerate() {
        if position == 0 || values[index] != values[order[position - 1]] {
            current += 1;
        }
        ranks.push(current);
    }
    ranks
}

fn tied_pairs(ranks: &[usize]) -> i64 {
    let highest = ranks.iter().copied().max().unwrap_or(0);
    let mut counts = vec![0i64; highest + 1];
    for &rank in ranks {
        counts[rank] += 1;
    }
    counts.iter().map(|&count| count * (count - 1) / 2).sum()
}

fn discordant_pairs(first: &[usize], second: &[usize]) -> i64 {
    let size = first.len();
    let ceiling = second.iter().copied().max().unwrap_or(0) + 1;
    let mut tree = vec![0i64; ceiling + 1];
    let mut discordant = 0i64;
    let mut inserted = 0usize;
    let mut cursor = 0usize;
    while inserted < size {
        while cursor < size && first[inserted] == first[cursor] {
            discordant += inserted as i64;
            let mut index = second[cursor];
            while index != 0 {
                discordant -= tree[index];
                index &= index - 1;
            }
            cursor += 1;
        }
        while inserted < cursor {
            let mut index = second[inserted];
            while index < ceiling {
                tree[index] += 1;
                index += index & index.wrapping_neg();
            }
            inserted += 1;
        }
    }
    discordant
}

/// Kendall's tau-b with ties, by Knight's O(n log n) algorithm as scipy implements it.
pub fn kendall_tau_b(first: &[f64], second: &[f64]) -> f64 {
    let size = first.len();
    if size != second.len() || size < 2 {
        return f64::NAN;
    }
    let mut by_second: Vec<usize> = (0..size).collect();
    by_second.sort_by(|&left, &right| second[left].total_cmp(&second[right]));
    let second_dense = dense_ranks_in_order(second, &by_second);
    let mut second_rank = vec![0usize; size];
    for (position, &index) in by_second.iter().enumerate() {
        second_rank[index] = second_dense[position];
    }
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by(|&left, &right| match first[left].total_cmp(&first[right]) {
        Ordering::Equal => second_rank[left].cmp(&second_rank[right]),
        unequal => unequal,
    });
    let first_ranks = dense_ranks_in_order(first, &order);
    let second_ranks: Vec<usize> = order.iter().map(|&index| second_rank[index]).collect();
    let discordant = discordant_pairs(&first_ranks, &second_ranks);
    let mut joint_ties = 0i64;
    let mut run = 1i64;
    for position in 1..=size {
        if position < size
            && first_ranks[position] == first_ranks[position - 1]
            && second_ranks[position] == second_ranks[position - 1]
        {
            run += 1;
        } else {
            joint_ties += run * (run - 1) / 2;
            run = 1;
        }
    }
    let first_ties = tied_pairs(&first_ranks);
    let second_ties = tied_pairs(&second_ranks);
    let total = (size as i64) * (size as i64 - 1) / 2;
    if first_ties == total || second_ties == total {
        return f64::NAN;
    }
    let difference = total - first_ties - second_ties + joint_ties - 2 * discordant;
    let tau = difference as f64
        / ((total - first_ties) as f64).sqrt()
        / ((total - second_ties) as f64).sqrt();
    tau.clamp(-1.0, 1.0)
}
