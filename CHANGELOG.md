# Changelog

All notable changes to popfidelity are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow
[Semantic Versioning](https://semver.org/). One version covers the Rust core, the
Python package and the R package.

## [Unreleased]

### Added

- `popfidelity report` adds a plain-language verdict under each table, from the
  limiting component: adaptability says whether the model flattens or exaggerates the
  differences between groups, structure whether the order of the groups or their
  separation fails.
- `popfidelity score` writes `score_manifest.json`: the sha256 of its input files, the
  library version, the arguments, and per question and condition the survey cells
  dropped because the model lacks them or has fewer than `--min-valid` valid answers.
  Before, those cells left the scores without a trace.
- `popfidelity aggregate records` writes `<out>.provenance.json`: the run, the hashes of
  the configuration, the respondents and every record and manifest file, and of the
  cells table. `score` embeds it and checks that it still matches the scored file.
- `popfidelity report` ends with a Provenance section from the manifest, and accepts
  `--manifest` when the manifest is not beside `groups.csv`.
- `popfidelity compare --survey S --a A --b B` scores two models on the cells they share
  and writes `comparison.csv`: the difference in PFS for the population and every
  subgroup, a bootstrap interval with `--bootstrap`, and `binding_changed`, which says
  whether the limiting component differs between the models. `paired.csv` keeps every
  component of both. Before, a paired comparison on the command line needed a base
  condition in the same table (`score --base-source`) and gave no interval.
- `popfidelity.uncertainty.bootstrap_difference` returns percentile intervals for the
  score of one model minus another, both resampled on the same cells in every draw. The
  R package does not have it yet.

## [0.2.0] - 2026-11-21

### Added

- The scored tables carry `rho_orientation`, the Spearman correlation between the
  survey's and the model's cell means, beside `rho_structure`. `compare` adds
  `base_rho_orientation` and its change, and the cell bootstrap and the permutation
  null report it.
- The toy example gains model M4, which exchanges the first and the last group: it
  keeps every pairwise distance and reverses the order of the group means.
- The elicitation guide documents the backend option `max_top_logprobs` for endpoints
  that return fewer than 20 alternatives, and what such a cap leaves out.
- The `openai_compatible` backend option `ntp_max_tokens` lets a next-token request
  generate more than one token, for endpoints that refuse a one-token limit (some
  OpenAI models) and models that think before answering. The option probabilities
  are read at the first answer token, after any closing `</think>` tag, whitespace
  and template tokens, for chat and completions transports; the manifest's backend
  block records the limit and `estimate()` counts it.
- The elicitation guide describes how next-token probabilities from hosted models
  behave: they can vary between identical requests at temperature 0, do not depend
  on temperature on OpenAI, and on models that think amount to one sampled answer
  per request.
- The elicitation guide warns that on scales of nine or more options the default
  letter of option 9, I, is also the first token of many refusals, which next-token
  elicitation then counts as option 9, and shows how to skip I with per-option
  `canonical` and `token`.
- The `openai_compatible` backend options `extra_body`, fields added to every request
  (OpenRouter's `provider` and `reasoning` settings), and `drop`, parameters never
  sent. The manifest's backend block records both.
- Token usage in records and manifests includes reasoning tokens
  (`completion_tokens_details.reasoning_tokens`, part of the output tokens), cached
  input tokens from OpenAI-compatible endpoints (`prompt_tokens_details.cached_tokens`)
  and the provider's reported cost where it gives one (OpenRouter's `usage.cost`).
  `--token-count` prints the reasoning tokens and the reported cost after a run.
- `budget: {tokens: N}` in an elicitation config stops the run once its requests,
  probe requests included, have used N input and output tokens as the provider
  reports them; `run()` raises `popfidelity.elicit.BudgetReached` and `popfidelity
  elicit` exits with status 3, keeping the records finished so far.

### Changed

- Structure includes the orientation term of the revised Population Fidelity paper:
  `S_struct = max(0, min(rho, rho_orient))`, where `rho_orient` correlates the
  cells' mean answers `nEMD(p, (1, 0, ..., 0))`. A model that reverses the order of
  the cells no longer earns structure from its pairwise distances, and a survey
  whose cells share one mean answer is scored as before. The Pearson and Kendall
  variants use their statistic for both correlations, the unclipped variant takes
  the signed minimum, and `round_pairs` rounds the cell means with the pairwise
  distances. The cell means are summed in NumPy's order, so cells whose means tie
  in arithmetic rank as they do in the paper's code. `score_structure`, `pfs`,
  `pfs_with_center` and `binding_component` change wherever `rho_orient` is below
  `rho`; in the CES example both `economy_retro` rows fall to a PFS of zero.
- The next-token probe asks its prompts concurrently, up to `backend.concurrency`,
  and its answers become the records of those prompts instead of being asked again
  with the same seed; prompts with stored answers are not asked again for the probe
  of a resumed run. A probe request that fails still stops the run.

### Fixed

- Reading a CSV table or respondent file no longer raises `Pandas4Warning` on pandas
  3.1, which deprecated `float_precision` and reads floats exactly by default; older
  pandas still gets `float_precision="round_trip"`, without which about three in ten
  values of a random sample read back inexactly.
- The OpenAI-compatible backend no longer stops sending `logprobs` when an endpoint
  rejects `top_logprobs`, whose name contains it; next-token elicitation then
  returned no answers for the rest of the run. Parameters are matched by the error's
  `param` field or by their whole name, a `top_logprobs` above the endpoint's stated
  maximum ("less than or equal to 5", "[0, 5]") is lowered to it, and a rejected
  `logprobs` raises a `RuntimeWarning`.
- `ntp: {top_logprobs: N}` in an elicitation config sets the number of alternatives
  that next-token requests ask for; the backends read `top_logprobs` only from the
  backend options, so the configured value reached the manifest but not the request.
- The full-answer parser reads a reply that starts with an option's number as that
  option's letter taken from its `token`, so options lettered other than A, B, C, …
  map correctly, and numbers of two digits map to their option ("10. …" was read as
  "A0. …" and failed to parse).
- A run whose folder holds records of another replicate stops with a `SpecError`.
  Records are kept per prompt whatever the replicate, so a second replicate under
  the same run name found every prompt done, asked nothing and rewrote the
  manifests as if it had run. The elicitation guide says to give each replicate its
  own run name.

## [0.1.2] - 2026-10-21

### Added

- `popfidelity elicit --token-count` prints the input and output tokens that the
  pending prompts will use before a run, and the tokens the provider billed after
  it. The Anthropic backend counts input tokens with the Messages token-counting
  endpoint; the OpenAI-compatible backend estimates them with `tiktoken`, which the
  `api` extra now installs. `popfidelity.elicit.estimate()` returns the same
  projection.
- Every elicitation record and each question's `manifest.json` store the tokens the
  provider reported, under `usage`.

### Fixed

- The full-answer parser reads replies that repeat the `Answer:` label, as chat
  models such as `gpt-4.1-mini` do; those replies failed to parse.

## [0.1.1] - 2026-10-03

### Added

- The Python and R packages ship the toy and CES example files that the quickstart
  reads, found with `popfidelity.examples.path()` in Python and `example_path()` in
  R, so the quickstart runs after an install without a clone of the repository.
- `popfidelity fetch-example ces` writes the CES survey cells, model cells,
  questions and facets to a folder for the command-line quickstart.

### Fixed

- The registry credits centre alignment to Boelaert et al. (2025), who introduced
  it, instead of Anonymous (2026).
- The getting-started guide scores subgroups on the CES cells; it applied the CES
  facets to the toy cells, whose labels do not match their pattern.
- The README and the documentation say that the examples run end to end from a
  clone of the repository.

## [0.1.0] - 2026-10-02

### Added

- Population Fidelity Score with its accuracy, adaptability and structure
  components, centre alignment, the binding component and the nine
  specifications of the paper's sensitivity analysis.
- Scores for the pooled population and every facet level, paired tuned-against-base
  comparisons on common cells, replicate pooling with t intervals and
  cross-question aggregation.
- Twenty distances and divergences, the OpinionQA, GlobalOpinionQA, Meister,
  SimBench, SubPOP and WorldValuesBench scores, dispersion and homogenisation
  measures, the Mantel test, null baselines, cell bootstrap and permutation nulls,
  and reliability statistics (ICC, Krippendorff's alpha, Fleiss' kappa, Cronbach's
  alpha).
- A registry of 126 measures and 17 benchmarks, each with the work it comes from
  and the work that applied it to language models, read by Python, R and the docs.
- Elicitation of next-token and full-answer distributions from OpenAI-compatible
  endpoints (OpenAI, vLLM, llama.cpp, Hugging Face, OpenRouter and others), Ollama,
  Anthropic, Google and local transformers, with resumable JSON-lines records.
- The `popfidelity` command line: `score`, `aggregate`, `elicit`, `report`,
  `fetch-example`, `registry` and `version`.
- The R package, built on the same Rust core through extendr, with tables equal to
  the Python ones at 1e-12 in a parity check over 19 tables.
- A components plot in Python (`plot` extra) and R (ggplot2), and a Markdown report.
- Examples: the paper's toy models, the Cooperative Election Study with a local
  Ollama model, the Twin-2K-500 digital twins against a human retest ceiling,
  GlobalOpinionQA countries fetched at run time, and the Machine Bias specs that
  recompute the paper's tables.
- A documentation site with the measure catalogue, the benchmarks and a
  bibliography whose DOIs and arXiv identifiers are checked against Crossref and arXiv.
