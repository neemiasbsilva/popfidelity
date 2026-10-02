# GlobalOpinionQA: one model, ninety countries

[GlobalOpinionQA](https://huggingface.co/datasets/Anthropic/llm_global_opinions)
(Durmus et al., COLM 2024, [arXiv:2306.16388](https://arxiv.org/abs/2306.16388))
collects the answers of national samples to Pew Global Attitudes and World Values
Survey questions. Its licence, CC BY-NC-SA 4.0, does not fit this repository, so
nothing from it is committed: `fetch.py` downloads it at run time and every file
it writes, and every score built from it, stays in the ignored `data/`,
`records/` and `results/` folders.

Here each country is a cell. `fetch.py` takes four World Values Survey items
answered in 90 countries (the importance of religion and of politics, trust in
people, and whether abortion can be justified), drops the "don't know" and "no
answer" options, renormalises the rest, and writes a respondent file that gives
the model one country per interview.

```bash
python examples/globalopinionqa/fetch.py
popfidelity elicit --config examples/globalopinionqa/elicit/ollama.yaml --mode ntp
popfidelity aggregate records --config examples/globalopinionqa/elicit/ollama.yaml \
    --out examples/globalopinionqa/results/model_cells.csv
popfidelity score --survey examples/globalopinionqa/data/survey_cells.csv \
    --model examples/globalopinionqa/results/model_cells.csv \
    --questions examples/globalopinionqa/data/questions.yaml \
    --min-valid 20 --out examples/globalopinionqa/results
```

The next-token run of `qwen3-vl:2b` takes 360 requests and under a minute on a
laptop. The benchmark's own score and PFS tell different stories:

| Item | GlobalOpinionQA similarity | Accuracy | Adaptability ratio | Structure | PFS |
| --- | --- | --- | --- | --- | --- |
| Importance of religion | 0.698 | 0.810 | 0.118 | 0.270 | 0.295 |
| Importance of politics | 0.693 | 0.790 | 0.166 | 0.028 | 0.154 |
| Trust in people | 0.630 | 0.588 | 0.303 | 0.097 | 0.259 |
| Abortion justifiable | 0.613 | 0.827 | 0.060 | 0.000 | 0.000 |

Similarity, `1 - JS distance` averaged over countries, rewards a model that sits
near every country's answers. The adaptability ratios show what it hides: the
model's countries are 3 to 17 times closer to one another than the real ones,
because naming a country barely moves its answers. Compute the similarity with
`popfidelity.alignment.globalopinionqa_similarity` or
`align_globalopinionqa_similarity` in R.
