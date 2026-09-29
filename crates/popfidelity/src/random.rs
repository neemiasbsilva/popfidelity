const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(GOLDEN_GAMMA);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// A xoshiro256++ generator seeded through SplitMix64, giving the same numbers on every platform and binding.
#[derive(Debug, Clone)]
pub struct Stream {
    state: [u64; 4],
}

impl Stream {
    /// The generator for draw `stream` of a computation seeded with `seed`.
    pub fn new(seed: u64, stream: u64) -> Stream {
        let mut mixer = stream;
        let offset = splitmix(&mut mixer);
        let mut seeder = seed ^ offset;
        let mut state = [0u64; 4];
        for word in &mut state {
            *word = splitmix(&mut seeder);
        }
        if state == [0; 4] {
            state[0] = 1;
        }
        Stream { state }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let shifted = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= shifted;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// A uniform number in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform integer in `[0, bound)` by Lemire's unbiased multiply-and-reject method.
    pub fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        let mut product = u128::from(self.next_u64()) * u128::from(bound);
        let mut low = product as u64;
        if low < bound {
            let threshold = bound.wrapping_neg() % bound;
            while low < threshold {
                product = u128::from(self.next_u64()) * u128::from(bound);
                low = product as u64;
            }
        }
        (product >> 64) as u64
    }

    /// Shuffles in place by Fisher-Yates.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            let other = self.below(index as u64 + 1) as usize;
            items.swap(index, other);
        }
    }

    /// A random permutation of `0..count`.
    pub fn permutation(&mut self, count: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..count).collect();
        self.shuffle(&mut order);
        order
    }

    /// `count` indices drawn uniformly from `0..population` with replacement.
    pub fn resample(&mut self, population: usize, count: usize) -> Vec<usize> {
        (0..count)
            .map(|_| self.below(population as u64) as usize)
            .collect()
    }

    /// Option counts of `draws` independent answers drawn from `distribution`.
    pub fn multinomial(&mut self, distribution: &[f64], draws: usize) -> Vec<u64> {
        let mut counts = vec![0u64; distribution.len()];
        let mut cumulative = Vec::with_capacity(distribution.len());
        let mut running = 0.0;
        for share in distribution {
            running += share;
            cumulative.push(running);
        }
        for _ in 0..draws {
            let point = self.next_f64() * running;
            let index = cumulative
                .iter()
                .position(|&bound| point < bound)
                .unwrap_or(distribution.len() - 1);
            counts[index] += 1;
        }
        counts
    }
}
