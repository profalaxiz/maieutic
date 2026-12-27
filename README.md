
# Maieutic
**Built with Qwen.**

*Guiding reasoning, not giving answers.*

Maieutic is an adaptive Socratic tutoring framework that guides
students toward understanding through questioning, feedback,
and personalized teaching strategies.

The project explores how small language models, student knowledge
modeling, pedagogical action selection, and reinforcement learning
can be combined to develop adaptive educational agents.

## Current Status

Under active development (V3 prototype)

The dataset covers Transformer fundamentals, while the
current interactive prototype focuses on causal self-attention.

## Architecture

Maieutic follows a hybrid architecture consisting of five
main components:

- **Student Assessor** - Evaluates student responses using
  an LLM based assessment rubric.
- **Student State** - Tracks understanding, attempts,
  consecutive difficulties, hints, and mastery verification.
- **Teaching Policy** - Selects pedagogical actions based
  on the student state.
- **Response Generator** - Generates action-conditioned
  tutoring responses using a fine-tuned language model.
- **Deterministic Verifier** - Evaluates structured exercises
  before allowing concept completion.

## Pedagogical Actions

| Action | Purpose |
|---|---|
| ASSESS | Evaluate existing knowledge |
| PROBE | Challenge the student's reasoning |
| HINT | Provide incremental guidance |
| CORRECT | Address persistent misconceptions |
| EXPLAIN | Explain concepts through examples or analogies |
| VERIFY | Test knowledge application |
| ADVANCE | Proceed after successful verification |

## Dataset

A custom pedagogical dialogue dataset covering seven topics
and 35 misconceptions in Transformer fundamentals.

| Statistic | Count |
|---|---:|
| Original dialogues | 100 |
| Validated usable dialogues | 82 |
| Quarantined dialogues | 18 |
| Training dialogues | 49 |
| Validation dialogues | 16 |
| Test dialogues | 17 |
| SFT training examples | 150 |
| SFT validation examples | 50 |

Dataset splits are grouped by misconception to reduce
information leakage between training and evaluation.
For dataset provenance, preprocessing details and
acknowledgments, see the [dataset documentation](data/README.md).

## Models

| Component | Model |
|---|---|
| Initial tutor baseline | Llama 3.2 3B Instruct |
| SFT base model | Qwen2.5-3B-Instruct |
| Student assessor | Qwen2.5-7B |
| Fine-tuned tutor | Maieutic SFT v1 |
| Local inference | Ollama |

## Supervised Fine-Tuning

Maieutic SFT v1 was trained using Quantized Low-Rank
Adaptation (QLoRA) with completion-only supervision.

| Configuration | Value |
|---|---|
| Base model | Qwen2.5-3B-Instruct |
| Training quantization | 4-bit NF4 |
| LoRA rank | 8 |
| Trainable parameters | 1,843,200 |
| Trainable parameter ratio | 0.0597% |
| Learning rate | 2e-4 |
| Effective batch size | 8 |
| Epochs | 3 |
| Hardware | NVIDIA Tesla T4 |
| Peak GPU memory | 5.51 GiB |

## Preliminary Results

### Supervised Fine-Tuning

| Metric | Baseline | SFT |
|---|---:|---:|
| Validation loss | 2.8278 | 1.9146 |
| Completion perplexity | 16.9085 | 6.7842 |

- Validation loss reduction: **32.29%**
- Completion perplexity reduction: **59.88%**

### Held-Out Response Evaluation

Preliminary manual rubric evaluation on 51 paired
held-out response cases covering seven unseen misconceptions.

The comparison was performed between the baseline and
SFT models using NF4 quantization, before local GGUF deployment.

| Metric | Baseline | SFT |
|---|---:|---:|
| Overall rubric score | 67.06% | 80.78% |
| Teaching action compliance | 23.53% | 64.71% |
| Factual accuracy | 80.39% | 88.24% |
| Pedagogical quality | 33.33% | 60.78% |

These results are based on a small, manually evaluated
benchmark and should not be interpreted as evidence of
real-world learning effectiveness.

### Local Deployment

The LoRA adapter was merged into the base model, converted
to GGUF, and quantized for local CPU inference.

| Format | Model Size |
|---|---:|
| FP16 GGUF | 5.754 GiB |
| Q4_K_M GGUF | 1.797 GiB |

Model size reduction: **68.76%**

### Integration Testing

The V3 prototype was evaluated using four simulated
student scenarios:

- Confident incorrect student
- Confused uncertain student
- Knowledgeable student
- Verification failure and recovery

All four sessions achieved successful concept verification,
with no premature concept completion.

Assessment and response-generation errors were observed
and documented for future optimization.


## Quick Start

### Requirements

- Python 3.12
- Ollama
- GPU recommended for fine-tuning, but not required for inference

### Installation

Clone the repository:

```bash
git clone https://github.com/profalaxiz/maieutic.git
cd maieutic
```

Create and activate a virtual environment (Windows):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install Ollama from https://ollama.com/ and ensure it is running.

Download the student assessor model:

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
```

### Run Maieutic

Template-based adaptive tutor:

```bash
python scripts/chat_tutor_v3.py --generator template
```

Fine-tuned adaptive tutor:

```bash
python scripts/chat_tutor_v3.py --generator sft
```

The SFT version requires the locally deployed
`maieutic:sft-v1` model. Model weights are not currently
distributed with this repository.

### Training

The supervised fine-tuning pipeline is available in:

`notebooks/maieutic_qlora_training.ipynb`

Training was performed using QLoRA on a Tesla T4 GPU
through Google Colab.


## Implemented

- Transformer fundamentals curriculum
- Synthetic pedagogical dialogue generation
- Dataset assessment and cleaning
- Misconception-based dataset splitting
- Local LLM inference
- LLM-based student assessment
- Structured student state management
- Rule-based teaching policy
- Action-conditioned response generation
- Deterministic mastery verification
- Baseline evaluation
- QLoRA supervised fine-tuning
- Held-out response evaluation
- Model merging and GGUF quantization
- Local deployment and integration testing

## Third-Party Models

Maieutic SFT v1 is based on
[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).

The base model is subject to the
[Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE).

Pretrained weights, merged checkpoints and fine tuned model
weights are not distributed in this repository.


## Technologies

Python, PyTorch, Hugging Face Transformers, PEFT,
BitsAndBytes, Ollama, llama.cpp, NumPy, Matplotlib.

## Research Motivation

Maieutic investigates how adaptive tutoring agents can move past just giving out answers and start making smart, step-by-step teaching decisions.

The long-term objective is to explore reinforcement learning
for optimizing teaching strategies based on student
understanding, pedagogical quality, and learning efficiency.


## License

The original source code and software documentation of
Maieutic are licensed under the [MIT License](LICENSE).

Third-party models and datasets remain subject to their
respective licenses. The MIT License does not extend to
model weights or datasets.