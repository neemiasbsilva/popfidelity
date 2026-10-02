# Examples

Each example holds the survey cells that serve as ground truth, the model answers or
the configuration that produces them, and the scored tables.

| Example | Survey | Model answers | Shows |
| --- | --- | --- | --- |
| [toy](toy/) | the paper's four binary cells and its three-group opinion scale | models M1 to M3 | equal accuracy, different fidelity |
| [ces](ces/) | Cooperative Election Study 2024, 96 cells (CC0) | qwen3-vl:2b on Ollama, next-token and full answers; configurations for OpenAI, Anthropic, Google, vLLM, Hugging Face and local transformers | the whole pipeline: elicit, aggregate, score, report |
| [twin2k](twin2k/) | Twin-2K-500 wave 4, 24 cells (CC BY 4.0) | GPT-4.1-mini digital twins with a full persona or demographics only, and the same people's earlier answers | a proprietary model scored without an API key, against a human retest ceiling |
| [globalopinionqa](globalopinionqa/) | GlobalOpinionQA, four World Values Survey items in 90 countries (CC BY-NC-SA, fetched at run time) | qwen3-vl:2b on Ollama, one country per interview | why the benchmark's own similarity hides that the model barely changes its answers between countries |
| [machine-bias](machine-bias/) | World Values Survey cells of the Machine Bias study | archived GPT-4, Llama and Mixtral answers, and the paper's fine-tuned models | the paper's tables recomputed by the library |

Run every scoring step again with `./run.sh examples`.
