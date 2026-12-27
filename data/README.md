
# Maieutic Pedagogical Dataset

## Overview

A synthetic Socratic tutoring dataset designed for teaching
Transformer fundamentals and investigating adaptive
pedagogical strategies.

The dataset covers seven topics and 35 predefined
misconceptions.

## Data Provenance

The original corpus contains 100 pedagogical dialogues.

| Source | Dialogues |
|---|---:|
| Manually authored | 2 |
| OpenAI GPT-OSS-20B | 84 |
| Qwen3.8-27B | 14 |
| Total | 100 |

LLM generated dialogues were produced using the Groq API.

MathDial was consulted as a methodological reference for
pedagogical dialogue structure. The Transformer curriculum,
misconceptions and synthetic dialogues were developed
separately.

## Dataset Statistics

| Topic | Dialogues |
|---|---:|
| T01 | 14 |
| T02 | 14 |
| T03 | 14 |
| T04 | 16 |
| T05 | 14 |
| T06 | 14 |
| T07 | 14 |

## Quality Control

The dataset underwent:

- JSON schema validation
- Dialogue structure validation
- LLM based quality assessment
- Manual correction and review
- Semantic quality review for supervised fine-tuning
- Quarantine of unsuitable dialogues



## Dataset Splits

| Split | Dialogues | Unique misconceptions |
|---|---:|---:|
| Training | 49 | 21 |
| Validation | 16 | 7 |
| Test | 17 | 7 |
| Quarantined | 18 | — |



## Supervised Fine-Tuning

The SFT dataset was constructed from the reviewed training
and validation dialogues.

| Split | Examples |
|---|---:|
| Training | 150 |
| Validation | 50 |

The SFT examples use conversational prompt completion
formatting with completion only supervision.

The held out test split was not used for SFT training.

## Directory Structure

- `raw/transformers/`: Source dialogues, misconception
  definitions, quality assessments and correction logs.
- `processed/`: Dataset splits and quarantined dialogues.
- `processed_sft_reviewed/`: Semantically reviewed dialogues.
- `sft/`: Prompt completion training examples.
- `benchmark/`: Response generation evaluation cases.
- `evaluation/`: Student assessment development examples.

## Limitations

- Small dataset size.
- Limited to Transformer fundamentals.
- Predominantly synthetic dialogues.
- Potential factual and pedagogical errors.
- Generation model imbalance.
- Potential biases inherited from generation models.
- Limited evidence of real-world educational effectiveness.

This dataset is intended for experimental educational NLP
research, rather than as a validated representation of
real student learning behavior.

## Acknowledgments

MathDial:

Macina et al. (2023). MathDial: A Dialogue Tutoring Dataset
with Rich Pedagogical Properties Grounded in Math Reasoning
Problems. Findings of EMNLP 2023.

https://github.com/eth-nlped/mathdial

Generation models:

- https://huggingface.co/openai/gpt-oss-20b
- https://huggingface.co/Qwen/Qwen3.8-27B

Inference provider:

- https://groq.com/

Third-party datasets and pretrained model weights are not
redistributed as part of this dataset.
