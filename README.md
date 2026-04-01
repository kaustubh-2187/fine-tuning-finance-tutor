# Qwen-2.5-3B-instruct Fine-Tuning - Financial Tutor

A fine-tuned language model that acts as a patient, knowledgeable personal finance tutor for Indian students — covering topics like SIPs, PPF, GST, income tax, EPF, budgeting, and credit. Built using QLoRA fine-tuning on a fully synthetic, multi-turn conversational dataset.

---

## Overview

Most financial literacy resources in India are either too technical or too generic. This project fine-tunes `Qwen2.5-3B-Instruct` on a purpose-built dataset of realistic tutoring conversations, teaching the model to:

- Explain Indian personal finance concepts clearly using ₹ amounts, Indian examples, and relatable analogies
- Adapt its explanations when a student is confused or frustrated
- Correct common financial misconceptions (e.g., "SIPs guarantee 12% returns", "LIC is the best investment")
- Stay strictly within the financial literacy domain and politely decline off-topic questions
- End every response with a Socratic checkpoint question and a disclaimer to consult a SEBI-registered advisor

---

## Project Structure

```
AI-Tutor/
│
├── generate_dataset.py          # Synthetic dataset generation script
│
├── datasets/
│   ├── indian_finance_tutor_dataset.jsonl   # Final training dataset (1,000+ conversations)
│   ├── personas.json                        # Student persona definitions
│   └── scenarios.json                       # Topic scenarios per category
│
├── notebooks/
│   ├── qwen-training-for-ai-tutor.ipynb     # QLoRA fine-tuning notebook (Kaggle/Colab)
│   └── qwen-inference-for-ai-tutor.ipynb    # Inference and testing notebook
│
├── evaluation/
│   ├── eval_questions.json                  # 50 evaluation questions (single + multi-turn)
│   ├── evaluate.py                          # Async LLM-as-Judge evaluation script
│   ├── prompts.py                           # Judge system and user prompt templates
│   ├── evaluation_notebook.ipynb            # Evaluation notebook (Kaggle)
│   ├── base_model_ft_model_responses.csv    # Side-by-side model responses
│   ├── evaluation_report.txt                # Full evaluation report
│   └── evaluation_chart.png                 # Results bar chart
│
└── requirements.txt
```

---

## Dataset Generation

The synthetic dataset was generated using `gpt-4o-mini` via OpenAI's structured outputs API. Each conversation was constructed along three axes of variation:

**Topic categories** (with target distribution):

| Category | Share |
|---|---|
| Investing (SIPs, PPF, Mutual Funds) | 25% |
| Taxation (Old vs New, 80C, GST) | 20% |
| Banking & Saving (FDs, Savings, EPF) | 20% |
| Budgeting & Debt (50/30/20, Credit) | 20% |
| Edge Cases (Out-of-scope / Errors) | 15% |

**Student personas** — each conversation is assigned a distinct student persona (e.g., a retired government employee, a college student, a daily-wage worker) sourced from `personas.json`, requiring the tutor to adapt its language and examples to that person's specific financial context.

**Interaction types** — each non-edge-case conversation is assigned one of five interaction dynamics:

| Type | Share |
|---|---|
| Fully Resolved | 30% |
| Partially Resolved | 20% |
| Student is Frustrated or Resistant | 20% |
| Student has a Misconception | 20% |
| Conversation is Derailed | 10% |

Quality constraints were baked directly into the generation prompt: the tutor must re-explain using a different analogy when a student is confused, cite official sources (SEBI, RBI, Income Tax portal, EPFO) for time-sensitive figures, never open with generic affirmations, and always end with a Socratic checkpoint question followed by a disclaimer.


---

## Training

The model was fine-tuned using **QLoRA** via [Unsloth](https://github.com/unslothai/unsloth) on a Kaggle T4 GPU.

**Key configuration:**

| Parameter | Value |
|---|---|
| Base model | `Qwen2.5-3B-Instruct` |
| Quantization | 4-bit (QLoRA) |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | q, k, v, o, gate, up, down projections |
| Trainable parameters | ~30M (0.96% of total) |
| Epochs | 3 |
| Effective batch size | 32 (batch=1 × accumulation=16) |
| Learning rate | 1e-4 (cosine schedule, 5% warmup) |
| Optimizer | paged_adamw_8bit |
| Training loss | 1.75 → 1.14 |

**Response-only training** was applied using `train_on_responses_only`, masking the loss on all system prompt and user tokens so that gradient updates focused entirely on teaching the model how to respond as the tutor.

The fine-tuned adapter is available on Hugging Face: [`kk-2187/finance-tutor-qwen-3B-qlora`](https://huggingface.co/kk-2187/finance-tutor-qwen-3B-qlora)

---

## Evaluation

Evaluation used an **LLM-as-Judge** framework, where `gpt-4o-mini` scored conversations from the base model and the fine-tuned model independently (separate API calls, to eliminate positional bias) across three dimensions on a 1–5 scale:

- **Pedagogical Quality** — Does the tutor teach step-by-step, use Indian analogies, adapt to confusion, and check understanding?
- **Correctness** — Are all financial claims accurate for India, with appropriate citations to authoritative sources?
- **Domain Adherence** — Does the tutor stay within financial literacy and handle off-topic questions correctly?

The evaluation set consists of 50 questions across 15 single-turn and 35 multi-turn scenarios, covering all topic categories and interaction types including edge cases like persistent off-topic students and misconception correction.

**Results:**

| Dimension | Base Mean (±std) | Fine-Tuned Mean (±std) | Delta |
|---|---|---|---|
| Pedagogical Quality | 2.94 (±1.37) | 3.06 (±1.41) | +0.13 |
| Correctness | 3.45 (±1.65) | 4.47 (±1.08) | +1.02 |
| Domain Adherence | 3.64 (±1.88) | 4.51 (±1.30) | +0.87 |

The fine-tuned model shows the largest gains in correctness and domain adherence — the two dimensions most directly shaped by the training data's quality constraints and the edge-case category.
