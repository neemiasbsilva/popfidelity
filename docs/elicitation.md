# Eliciting answers

`popfidelity elicit --config run.yaml` interviews a model once per respondent and
question and stores every request as a JSON-lines record that a rerun resumes
from. Each respondent's demographics become prior question-and-answer turns, so the
prompt reads like a survey interview.

## Backends

| `backend.kind` | Endpoints | Next-token | Full answer |
| --- | --- | --- | --- |
| `openai_compatible` | presets `openai`, `vllm`, `llamacpp`, `hf-router`, `tgi`, `openrouter`, `together`, `fireworks`, `deepseek`, `gemini-openai`, or any `base_url` | where the endpoint returns log-probabilities | yes |
| `ollama` | Ollama's native generate API, raw prompts by default | yes | yes |
| `anthropic` | Claude models | no | yes |
| `google` | Gemini models | no | yes |
| `transformers` | a local Hugging Face model, exact softmax over the option tokens | yes | yes |

Keys come from environment variables or a `.env` file in the working directory
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` and others;
see `.env.example`).

## Next-token on hosted models

Next-token elicitation asks each profile once, at temperature 0. On hosted
endpoints that one answer is a draw, not a fixed value:

- The returned probabilities can vary between identical requests, with the same
  seed at temperature 0, by enough to matter beside the differences between
  cells. Repeating the run as replicates, each under its own run name, and
  averaging the passes reduces this, though passes are partly alike, so each adds
  less than an independent draw would.
- On OpenAI the returned log-probabilities do not depend on the request's
  temperature: they are the model's unscaled probabilities, so a temperature
  above 0 neither widens nor narrows them.
- On a model that thinks before answering, the answer token after the thinking is
  often nearly certain. Each request then amounts to one sampled answer, and a
  distribution needs as many requests as full answers would.

## A configuration

```yaml
schema_version: 1
run: ollama-qwen3-vl-2b
backend:
  kind: ollama
  model: qwen3-vl:2b
  base_url: ${OLLAMA_BASE_URL:-http://localhost:11434}
questions: ../questions.yaml
respondents: ../data/respondents_sample.csv
context: ../context.yaml
records: ../records
modes: [ntp, fa]
seed: 20240110
ntp: {top_logprobs: 20}
fa: {temperature: 0.7, max_tokens: 12, attempts: 20}
probe: {prompts: 32, min_mass: 0.10, degrade_to_fa: true}
```

Run it with `--dry-run` to count the requests, then with `--limit 8` before a full
run: hosted models are billed per request. Add `--token-count` to print the input
and output tokens of the pending prompts first, and the tokens billed after the run.
Anthropic counts the input tokens exactly; for OpenAI-compatible endpoints
`tiktoken` estimates them.

## Records and manifests

Every record holds the prompt and its SHA-256, the seed, the parsed answer or the
option shares with their probability mass, the attempts, the status, and the tokens
the provider reported. A `manifest.json` per question records the backend, its
capabilities, the sampling settings, the probe result, the summed token usage, the
respondent file's SHA-256 and the library version.
`popfidelity aggregate records --config run.yaml --out model_cells.csv` turns the
records into cells.
