# Machine Bias and the Population Fidelity paper

The specifications here, `questions.yaml` and `facets.yaml`, describe the four
World Values Survey questions and the seven demographic families of *Machine
Bias* (Boelaert et al., *Sociological Methods & Research* 2025,
[doi:10.1177/00491241251330582](https://doi.org/10.1177/00491241251330582)), which
the Population Fidelity paper builds on. Cell labels such as `Mexico 1996 NA <25
Low NA Single` are read into families by the label pattern, and survey years map
to waves.

The data are not redistributed here. The authors' replication package (MIT
licence; the World Values Survey extract inside it stays under the WVS terms) is on
OSF at [osf.io/yzect](https://osf.io/yzect/):

```bash
examples/machine-bias/fetch.sh
```

downloads it (349 MB) into `data/download/` and extracts it.

## Recomputing the paper's tables

With the paper's repository checked out next to this one and its upstream subset
extracted, the crosscheck recomputes the paper's population-fidelity tables
with this library and compares every value:

```bash
./run.sh crosscheck
```

It reproduces all 9,548 subgroup rows and all 5,952 paired rows of the paper's
tables, with differences at most 4.4e-16 and p-values within 1.5e-11 relative.
Set `POPFIDELITY_PAPER_REPOSITORY` when the paper's repository lives elsewhere.
