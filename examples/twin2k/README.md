# Twin-2K-500: digital twins against their people

[Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500)
(Toubia et al., *Marketing Science* 2025,
[doi:10.1287/mksc.2025.0262](https://doi.org/10.1287/mksc.2025.0262), CC BY 4.0)
asked 2,058 people more than 500 questions in four waves and released digital twins:
GPT-4.1-mini predictions of each person's wave-4 answers. This example scores those
twins on ten policy items ("Would you support or oppose placing a tax on carbon
emissions?" and nine more, five options from strongly oppose to strongly support),
so a proprietary model is scored without any API call.

`fetch.py` downloads the public files and writes:

- `data/survey_cells.csv`: the people's wave-4 answers, as shares in 24 cells of
  sex, age and party; cells with fewer than 20 people are left out.
- `data/model_cells.csv`: three sources on the same cells. `gpt-4.1-mini-persona`
  is the twin built from the person's full answers to waves 1 to 3,
  `gpt-4.1-mini-demographics` a twin given demographics only, and `human-retest`
  the same people's earlier answers to the same items, a test-retest ceiling.
- `data/respondents.csv`: each person's demographics, the interview context for
  asking your own model with `elicit/ollama.yaml` or `elicit/openai.yaml`.

```bash
python examples/twin2k/fetch.py
popfidelity score --survey examples/twin2k/data/survey_cells.csv \
    --model examples/twin2k/data/model_cells.csv --questions examples/twin2k/questions.yaml \
    --facets examples/twin2k/facets.yaml --out examples/twin2k/results
```

Averaged over the ten items (geometric mean for PFS):

| Source | Accuracy | Adaptability | Structure | PFS | Binding on most items |
| --- | --- | --- | --- | --- | --- |
| human-retest | 0.967 | 0.960 | 0.917 | 0.947 | structure |
| gpt-4.1-mini-persona | 0.792 | 0.613 | 0.697 | 0.659 | adaptability |
| gpt-4.1-mini-demographics | 0.734 | 0.444 | 0.680 | 0.577 | adaptability |

People answering again come close to a perfect score. The twins order the cells
reasonably well but misjudge how far apart they are, so adaptability binds their
score on most items. Twins built from a full persona exaggerate the differences
between cells (median adaptability ratio 1.55), while twins given demographics
only flatten them (0.40); the full persona helps on every component. Both kinds
under-use the middle option: people chose "neither oppose nor support" 16% of the
time, the persona twins 10% and the demographic twins 4%.

Cite Toubia et al. (2025) when you use these data.
