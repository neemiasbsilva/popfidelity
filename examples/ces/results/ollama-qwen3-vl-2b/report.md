# CES 2024 and qwen3-vl:2b on Ollama

## Population

| question | source | mode | score_accuracy | score_adaptability | score_structure | pfs | score_center | binding_component |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ideo5 | ollama-qwen3-vl-2b | fa | 0.879 | 0.818 | 0.000 | 0.000 | 0.922 | structure |
| relig_church | ollama-qwen3-vl-2b | fa | 0.865 | 0.938 | 0.032 | 0.296 | 0.893 | structure |
| economy_retro | ollama-qwen3-vl-2b | fa | 0.713 | 0.629 | 0.022 | 0.214 | 0.719 | structure |
| ideo5 | ollama-qwen3-vl-2b | ntp | 0.901 | 0.436 | 0.000 | 0.000 | 0.935 | structure |
| relig_church | ollama-qwen3-vl-2b | ntp | 0.900 | 0.387 | 0.084 | 0.307 | 0.924 | structure |
| economy_retro | ollama-qwen3-vl-2b | ntp | 0.744 | 0.151 | 0.145 | 0.254 | 0.748 | structure |

## The 5 subgroups with the lowest PFS

| question | source | mode | group | level | n_cells | score_accuracy | score_adaptability | score_structure | pfs | score_center |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ideo5 | ollama-qwen3-vl-2b | fa | gender | Female | 48 | 0.877 | 0.863 | 0.000 | 0.000 | 0.919 |
| economy_retro | ollama-qwen3-vl-2b | ntp | education | Some college | 32 | 0.726 | 0.135 | 0.000 | 0.000 | 0.728 |
| economy_retro | ollama-qwen3-vl-2b | fa | age | 30-44 | 24 | 0.704 | 0.700 | 0.000 | 0.000 | 0.705 |
| ideo5 | ollama-qwen3-vl-2b | ntp | gender | Female | 48 | 0.901 | 0.392 | 0.000 | 0.000 | 0.931 |
| ideo5 | ollama-qwen3-vl-2b | ntp | gender | Male | 48 | 0.901 | 0.368 | 0.000 | 0.000 | 0.939 |

PFS is the geometric mean of accuracy, adaptability and structure (da Silva et al., 2026); centre alignment is reported beside it, not inside it.
