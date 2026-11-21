# Examples

The examples live in the
[repository](https://github.com/anonymous/popfidelity/tree/main/examples) with
their fetch scripts, elicitation configurations and scored tables. The Python and R
packages ship only the toy and CES files that the
[quickstart](getting-started.md) reads, so running an example end to end needs a
clone:

```bash
git clone https://github.com/anonymous/popfidelity
cd popfidelity
```

Each example's README gives its commands, run from the root of the clone.

| Example | Survey | Model answers | Shows |
| --- | --- | --- | --- |
| [Toy](https://github.com/anonymous/popfidelity/tree/main/examples/toy) | the paper's toy cells | models M1 to M4 | equal accuracy, different fidelity |
| [CES](https://github.com/anonymous/popfidelity/tree/main/examples/ces) | Cooperative Election Study 2024, 96 cells | qwen3-vl:2b on Ollama; configurations for OpenAI, Anthropic, Google, vLLM, Hugging Face and transformers | the whole pipeline |
| [Twin-2K-500](https://github.com/anonymous/popfidelity/tree/main/examples/twin2k) | Twin-2K-500 wave 4, 24 cells | GPT-4.1-mini digital twins and a human retest | a proprietary model scored without an API key |
| [GlobalOpinionQA](https://github.com/anonymous/popfidelity/tree/main/examples/globalopinionqa) | four World Values Survey items in 90 countries, fetched at run time | qwen3-vl:2b on Ollama, one country per interview | similarity against fidelity across countries |
| [Machine Bias](https://github.com/anonymous/popfidelity/tree/main/examples/machine-bias) | World Values Survey cells | archived and fine-tuned models | the paper's tables recomputed |

In the CES example, a 2-billion-parameter model is close to every cell on average
(accuracy 0.71 to 0.90) but does not order the cells as the survey does, so
structure binds: PFS is zero for four of the six question and mode pairs and 0.31
at most. In Twin-2K-500, people answering
the same items again reach PFS 0.95; digital twins reach 0.66 with a full persona
and 0.58 with demographics only, held back by adaptability.
