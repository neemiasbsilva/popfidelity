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

`ntp.top_logprobs` is the number of alternatives a next-token request asks for. An
endpoint that returns fewer refuses larger requests: set the backend option
`max_top_logprobs` to its limit. The `hf-router` and `tgi` presets set 5, and some
OpenAI models and providers behind OpenRouter also allow 5. With a cap, options
outside the returned tokens get no probability, so the renormalised shares leave
out the tail of the distribution; some endpoints also omit tokens of very low
probability and return fewer alternatives than asked for. The manifest records the
cap as `capabilities.max_top_logprobs`.

A next-token request asks for one output token. Some endpoints refuse that: some
OpenAI models answer `max_completion_tokens: 1` with "Could not finish the message
because max_tokens or model output limit was reached", and models that always think
emit their thinking first. For these, set the `openai_compatible` backend option
`ntp_max_tokens`, for example to 128. The reply may then run to that many tokens, all
billed, and the option probabilities are read at its first answer token: after the
last closing `</think>` tag, skipping whitespace and template tokens such as
`<|message|>`. On a model that thinks, that token is often nearly certain once the
thinking is done, so each request amounts to one sampled answer rather than a
distribution. `--token-count` counts the whole limit in its upper estimate.

Before a question's next-token prompts, the probe asks the first `probe.prompts` of
them, `backend.concurrency` at a time. If their mean answer mass is under
`probe.min_mass` and `degrade_to_fa` is set, the question is asked for full answers
instead; otherwise the probe's answers are stored as those prompts' records, so the
probe adds no requests, and a resumed run reads the probe from the stored records.

An `openai_compatible` backend sends the model, the prompt, the sampling settings and
`reasoning_effort`. `extra_body` adds fields to every request, for settings such as
OpenRouter's provider routing and reasoning, and `drop` names parameters never to
send (`temperature`, `seed`, `logprobs`, `top_logprobs` or `reasoning_effort`):

```yaml
backend:
  kind: openai_compatible
  preset: openrouter
  model: vendor/model-name
  extra_body:
    reasoning: {enabled: false}
    provider: {order: [provider-name], allow_fallbacks: false, require_parameters: true}
  drop: [seed]
```

The backend also stops sending a parameter that an endpoint's error names, but a
router that finds no provider for a parameter, as OpenRouter does with
`require_parameters: true`, does not name it.

`budget: {tokens: N}` stops a run once its requests, the probe's included, have used
N input and output tokens as the provider reports them. No request starts after that:
`run()` raises `BudgetReached` and `popfidelity elicit` exits with status 3, with the
finished records stored. Requests already sent still finish, so a run can pass the
budget by up to `backend.concurrency` requests, and a prompt stopped between
full-answer attempts is asked again when the run resumes, which starts a new count.
A budget needs a backend that reports usage (`openai_compatible` or `anthropic`).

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

## Replicates

`replicate: 2` repeats a run with new seeds. Records are kept per prompt under the
run name, so each replicate needs a `run` name of its own, such as
`gpt-4.1-mini-r2`; the runner refuses a replicate whose run folder holds another.

## Records and manifests

Every record holds the prompt and its SHA-256, the seed, the parsed answer or the
option shares with their probability mass, the attempts, the status, and the tokens
the provider reported: input, output, cached input, reasoning (part of output) and,
where the provider reports it as OpenRouter does, the cost in dollars. A `manifest.json` per question records the backend, its
capabilities, the sampling settings, the probe result, the summed token usage, the
respondent file's SHA-256 and the library version.
`popfidelity aggregate records --config run.yaml --out model_cells.csv` turns the
records into cells.
