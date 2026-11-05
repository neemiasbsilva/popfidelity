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

## Option letters

Options are lettered A, B, C, … by default: the prompt lists `'A. Very happy'`, a
full answer is matched against that string, and next-token elicitation reads the
token `' A'`.

On a scale of nine or more options the ninth letter is I, which is also the first
token of many refusals, such as "I can't determine the answer from the information
provided". Next-token elicitation counts the probability of such a refusal as
option 9, so on long scales a model that sometimes declines shifts the answers
towards option 9, more for the questions and respondents it declines most.
Full-answer parsing is not affected. Each option's `canonical` (the full-answer
string) and `token` (the next-token string) can be set, so a long scale can skip I:

```yaml
  - id: self_placement
    text: "Where would you place yourself on a scale from 1 to 10? {options}"
    options:
      - {label: "1", canonical: "A. 1", token: " A"}
      - {label: "2", canonical: "B. 2", token: " B"}
      - {label: "3", canonical: "C. 3", token: " C"}
      - {label: "4", canonical: "D. 4", token: " D"}
      - {label: "5", canonical: "E. 5", token: " E"}
      - {label: "6", canonical: "F. 6", token: " F"}
      - {label: "7", canonical: "G. 7", token: " G"}
      - {label: "8", canonical: "H. 8", token: " H"}
      - {label: "9", canonical: "J. 9", token: " J"}
      - {label: "10", canonical: "K. 10", token: " K"}
```

## Records and manifests

Every record holds the prompt and its SHA-256, the seed, the parsed answer or the
option shares with their probability mass, the attempts, the status, and the tokens
the provider reported. A `manifest.json` per question records the backend, its
capabilities, the sampling settings, the probe result, the summed token usage, the
respondent file's SHA-256 and the library version.
`popfidelity aggregate records --config run.yaml --out model_cells.csv` turns the
records into cells.
