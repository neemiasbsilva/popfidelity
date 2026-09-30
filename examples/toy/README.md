# The paper's toy examples

Two small examples from the Population Fidelity paper show why accuracy alone
misleads.

The **binary toy** has four cells answering yes or no, with survey shares of yes
0.2, 0.4, 0.6 and 0.8. Models M1, M2 and M3 all have a mean cell error of 0.2 and a
centre error of 0.2, yet they differ in fidelity:

| Model | Shares of yes | Adaptability | Structure | PFS |
| --- | --- | --- | --- | --- |
| M1 | 0.15, 0.25, 0.35, 0.45 | 0.5 | 1 | 0.737 |
| M2 | 0, 0.2, 0.4, 0.6 | 1 | 1 | 0.928 |
| M3 | 0, 0.3, 0.6, 0.3 | 1 | 0 | 0 |

M1 compresses the differences between cells, M2 keeps them and M3 scrambles which
cell is which. The **opinion-scale toy** repeats the point on a 101-point scale
with three groups, as in the paper's Figure 1: a collapsed model, an exaggerated
one and a swapped one.

```bash
python examples/toy/generate.py
popfidelity score --survey examples/toy/data/survey_cells.csv \
    --model examples/toy/data/model_cells.csv --questions examples/toy/questions.yaml \
    --round-pairs 10 --out toy-scores
```

`--round-pairs 10` rounds the pairwise distances to ten decimals before ranking,
which restores the exact ties the examples are built on; floating-point noise
would otherwise break them. `expected/population.csv` holds the scores at full
precision, and the Rust, Python and R test suites all check against it.
