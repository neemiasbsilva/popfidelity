# popfidelity

The Rust core of [popfidelity](https://github.com/CriticalMaking/popfidelity): the
Population Fidelity Score and the distances, alignment scores, dispersion,
structure, reliability and uncertainty measures used to compare language-model
answers to survey questions with a human population. The Python and R packages
call this crate, so both report the same numbers.

The crate has no dependencies and no unsafe code. A `Panel` holds one answer
distribution per cell, a subpopulation such as "women aged 18 to 29", over the
options of one question.

```rust
use popfidelity::{Panel, Variant, evaluate};

let survey = Panel::new(vec![0.2, 0.8, 0.4, 0.6, 0.6, 0.4, 0.8, 0.2], 4, 2)?;
let model = Panel::new(vec![0.0, 1.0, 0.2, 0.8, 0.4, 0.6, 0.6, 0.4], 4, 2)?;
let tied = Variant { round_pairs: Some(10), ..Variant::default() };
let (_, scores) = evaluate(&survey, &model, None, &tied)?;
assert!((scores.pfs - 0.8_f64.cbrt()).abs() < 1e-12);
# Ok::<(), popfidelity::Error>(())
```

`score_groups` and `compare` score the pooled population and every level of every
demographic family, and `registry::METRICS` lists every catalogued measure with
the work it comes from. The Population Fidelity Score is defined in da Silva et
al. (2026), [arXiv:2609.36253](https://arxiv.org/abs/2609.36253).

Licensed under the Apache License, Version 2.0.
