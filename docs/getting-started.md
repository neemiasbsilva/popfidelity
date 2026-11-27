# Getting started

## Install

=== "Python"

    ```bash
    pip install popfidelity
    pip install "popfidelity[api]"
    ```

    The first line installs the scoring library and the command line; the `api`
    extra adds the clients for hosted models, `local` adds transformers and
    `parquet` adds Parquet tables. PyPI has wheels for Linux, macOS and Windows on
    Python 3.11 and newer; anywhere else pip builds from source, which needs a Rust
    toolchain.

=== "R"

    ```r
    remotes::install_github("anonymous/popfidelity", subdir = "r")
    ```

    The package compiles its Rust core, so it needs Cargo and rustc 1.85 or newer,
    as `SystemRequirements` states.

=== "Rust"

    ```bash
    cargo add popfidelity
    ```

    The core crate has no dependencies and needs Rust 1.85 or newer.

=== "From a clone"

    ```bash
    git clone https://github.com/anonymous/popfidelity
    cd popfidelity
    uv sync --locked --group dev --extra api --extra parquet
    ./run.sh test
    ```

## Score a model in Python

The paper's toy example has four cells answering yes or no. Model M2 keeps the
survey's differences between cells but shifts every cell by 0.2.

```python
import popfidelity as pf
from popfidelity.examples import toy

cells = toy()
survey, model = cells["survey"], cells["M2"]
scores = pf.score(survey, model, pf.Variant(round_pairs=10))
print(scores["pfs"], scores["score_accuracy"], scores["binding_component"])
```

`pf.Cells` holds one row per cell and one column per option. Build cells from a
long table with `pf.Cells.from_long`, read a whole file with
`popfidelity.io.read_cells`, or aggregate respondents with
`popfidelity.aggregate.survey_cells`.

Subgroups come from facets, the demographic families each cell belongs to. The
package ships the CES example: 96 cells of the Cooperative Election Study 2024,
labelled by gender, age, race and education, the answers of a small local model,
and the questions and facets that describe them. `examples.path` finds its files:

```python
from popfidelity import examples
from popfidelity.io import read_cells

ces = examples.path("ces")
questions = pf.read_questions(ces / "questions.yaml")
survey = read_cells(ces / "survey_cells.csv", questions)["ideo5"]
model = read_cells(ces / "model_cells.csv", questions, mode="ntp")["ideo5"]
facets = pf.read_facets(ces / "facets.yaml").from_labels(survey.labels)
groups = pf.score_groups(survey, model, facets)
```

`groups` has one row for the pooled population and one for every level of every
family, with the components, their diagnostics and the binding component.

## Score a model in R

```r
library(popfidelity)
toy <- example_toy()
pfs_score(toy$survey, toy$M2, pfs_variant("tied", round_pairs = 10, based_on = "default"))
```

`example_path("ces", "survey_cells.csv")` finds the same CES files as `examples.path`
in Python.

The R functions mirror the Python ones with a family prefix: `pfs_`, `metric_`,
`align_`, `dispersion_`, `structure_`, `baseline_`, `uncertainty_` and
`reliability_`. Both packages call the same Rust code, and the parity check compares
their tables at 1e-12.

## Score from the command line

`fetch-example ces` writes the bundled CES files to a folder:

```bash
popfidelity fetch-example ces --dest ces
popfidelity score \
    --survey ces/survey_cells.csv \
    --model ces/model_cells.csv \
    --questions ces/questions.yaml \
    --facets ces/facets.yaml \
    --min-valid 20 --out scores
popfidelity report --groups scores/groups.csv --out scores/report.md
```

`score` writes `groups.csv`, `cells.csv` and `overall.csv`, plus `paired.csv` with
`--base-source` and `bootstrap.csv` with `--bootstrap`. It also writes
`score_manifest.json`: the sha256 of every input file, the library version, the
arguments, and the survey cells dropped for each question and condition, absent from the
model or below `--min-valid`. `report` reads it from beside `groups.csv` and ends with a
Provenance section. When the model cells come from `popfidelity aggregate records`, the
`.provenance.json` file written beside them, with the hashes of the run's records and
manifests, is carried into the score manifest.

## Compare two models

`compare` scores two models against the same survey on the cells they share and reports
the difference in PFS, with a bootstrap interval in which both models are resampled on
the same cells, and whether the limiting component changed:

```bash
popfidelity compare --survey survey_cells.csv \
    --a model_cells.csv --source-a gpt-4.1-mini-persona \
    --b model_cells.csv --source-b gpt-4.1-mini-demographics \
    --questions questions.yaml --facets facets.yaml \
    --min-valid 20 --bootstrap 1000 --out comparison
```

It writes `comparison.csv`, one row per question, subgroup and level with `delta_pfs` (a
minus b), `ci_low`, `ci_high`, `binding_a`, `binding_b` and `binding_changed`, and
`paired.csv` with every component of both models. `--a` and `--b` take tables of model
cells; `--source-a` and `--source-b` pick one `source` when a table holds several.

## Run the examples

The packages ship only the toy and CES files above. The [examples](examples.md),
with their fetch scripts, elicitation configurations and scored tables, live in the
repository, so they run from a clone:

```bash
git clone https://github.com/anonymous/popfidelity
cd popfidelity
```

Each example's README gives its commands, run from the root of the clone.
