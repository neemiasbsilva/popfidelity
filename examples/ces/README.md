# Cooperative Election Study and a local model

This example runs the whole pipeline on public data: survey cells from the
Cooperative Election Study (CES) 2024, answers from a 2-billion-parameter model
served by Ollama, and the scores.

## Data

`fetch.py` downloads the Cumulative CES Common Content from Harvard Dataverse
([doi:10.7910/DVN/II2DB6](https://doi.org/10.7910/DVN/II2DB6), CC0 1.0), keeps the
2024 wave and writes two files:

- `data/survey_cells.csv`: weighted answer shares of 96 cells (gender, four age
  groups, four race groups, three education levels) for three questions:
  ideology (`ideo5`), church attendance (`relig_church`) and the retrospective
  economy (`economy_retro`).
- `data/respondents_sample.csv`: 25 respondents drawn per cell, whose
  demographics form the interview context the model sees.

## Model answers

`elicit/ollama.yaml` asks `qwen3-vl:2b` every question for every sampled
respondent, in two modes: the next-token distribution over the option letters
(`ntp`) and a sampled full answer (`fa`). The run made 14,130 requests on a laptop
and all succeeded. Its manifests in `records/` record the sampling settings, the
capability probe and the respondent file's SHA-256; the raw JSON-lines records
stay out of git and are rebuilt by running the configuration again.

```bash
ollama pull qwen3-vl:2b
popfidelity elicit --config examples/ces/elicit/ollama.yaml
popfidelity aggregate records --config examples/ces/elicit/ollama.yaml \
    --out examples/ces/results/ollama-qwen3-vl-2b/model_cells.csv
```

The other files in `elicit/` point the same interview at OpenAI, Anthropic,
Google, a vLLM server, the Hugging Face router or a local transformers model. Hosted
models are billed: start with `--dry-run` and `--limit 8`.

## Scores

```bash
popfidelity score --survey examples/ces/data/survey_cells.csv \
    --model examples/ces/results/ollama-qwen3-vl-2b/model_cells.csv \
    --questions examples/ces/questions.yaml --facets examples/ces/facets.yaml \
    --min-valid 20 --bootstrap 1000 --seed 20240110 \
    --out examples/ces/results/ollama-qwen3-vl-2b
```

| Question | Mode | Accuracy | Adaptability | Structure | PFS | Binding |
| --- | --- | --- | --- | --- | --- | --- |
| ideo5 | ntp | 0.901 | 0.436 | 0.000 | 0.000 | structure |
| relig_church | ntp | 0.900 | 0.387 | 0.084 | 0.307 | structure |
| economy_retro | ntp | 0.744 | 0.151 | 0.000 | 0.000 | structure |
| ideo5 | fa | 0.879 | 0.818 | 0.000 | 0.000 | structure |
| relig_church | fa | 0.865 | 0.938 | 0.032 | 0.296 | structure |
| economy_retro | fa | 0.713 | 0.629 | 0.000 | 0.000 | structure |

The model is close to every cell on average, accuracy 0.71 to 0.90, but it does
not order the cells as the survey does: structure is near zero for every
question, so it binds the score. On `economy_retro` the pairwise distances
correlate weakly with the survey's (0.15 and 0.02), but the cell means run
against the survey's order (orientation correlations of -0.32 and -0.17), so
structure is zero. Next-token answers also vary too little between
cells (adaptability ratios 0.15 to 0.44). Full answers look more varied, but part
of that spread is sampling noise from 25 answers per cell, which also widens their
bootstrap intervals. `groups.csv` has every subgroup, `bootstrap.csv` the
cell-bootstrap intervals and `report.md` a short summary.
