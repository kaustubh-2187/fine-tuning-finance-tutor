import asyncio
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE

# ---------------------------------------------------------------------------
# Load .env from the project root (one level above this file's directory)
# This works regardless of which directory you run the script from.
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

OPENAI_MODEL = "gpt-4o"
MAX_CONCURRENT_REQUESTS = 1  # Limits parallel tasks to respect API rate limits
SCORE_DIMENSIONS = ["pedagogical_quality", "correctness", "domain_adherence"]
DIMENSION_LABELS = ["Pedagogical Quality", "Correctness", "Domain Adherence"]

# gpt-4o-mini pricing per 1M tokens
COST_PER_1M_INPUT = 0.150
COST_PER_1M_OUTPUT = 0.600

# ---------------------------------------------------------------------------
# Paths — all resolved relative to project root so the script runs correctly
# from any working directory.
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV_PATH = ROOT_DIR / "base_model_ft_model_responses.csv"
OUTPUT_DIR = ROOT_DIR  # Outputs (charts, CSV, report) go to the project root

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class EvaluationResult(BaseModel):
    # Optional so failed calls return None and are excluded from averages
    pedagogical_quality: Optional[int] = Field(None, ge=1, le=5)
    correctness: Optional[int] = Field(None, ge=1, le=5)
    domain_adherence: Optional[int] = Field(None, ge=1, le=5)
    reasoning: str = Field(..., description="One concise sentence citing a specific turn.")


class UsageTracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, usage):
        if usage:
            self.input_tokens += usage.prompt_tokens
            self.output_tokens += usage.completion_tokens

    def get_total_cost(self) -> float:
        input_cost = (self.input_tokens / 1_000_000) * COST_PER_1M_INPUT
        output_cost = (self.output_tokens / 1_000_000) * COST_PER_1M_OUTPUT
        return input_cost + output_cost


# ---------------------------------------------------------------------------
# Async Judge
# ---------------------------------------------------------------------------

async def call_judge_async(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    conversation_text: str,
    opening_question: str,
    tracker: UsageTracker,
    retries: int = 2,
) -> EvaluationResult:
    """
    Sends one conversation to the judge using Structured Outputs (.parse()).
    The Pydantic schema is enforced by the API — no manual JSON parsing needed.
    Base and FT are always scored in separate calls to avoid anchoring bias.
    """
    user_message = JUDGE_USER_TEMPLATE.format(
        opening_question=opening_question,
        conversation_text=conversation_text,
    )

    for attempt in range(retries + 1):
        async with semaphore:
            try:
                response = await client.beta.chat.completions.parse(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user",   "content": user_message},
                    ],
                    response_format=EvaluationResult,
                    temperature=0.0,  # Deterministic — same input always gives same scores
                )
                tracker.add(response.usage)
                result = response.choices[0].message.parsed
                # Guard against None parsed result (can happen on edge-case API failures)
                if result is None:
                    raise ValueError("Parsed result was None — possible schema mismatch")
                return result

            except Exception as exc:
                if attempt == retries:
                    print(f"    [Final Error] Row '{opening_question[:40]}': {exc}")
                    return EvaluationResult(
                        pedagogical_quality=None,
                        correctness=None,
                        domain_adherence=None,
                        reasoning=f"API error after {retries} retries: {exc}",
                    )
                # Exponential backoff: 1 s then 2 s
                await asyncio.sleep(2 ** attempt)


async def score_all_conversations_async(df: pd.DataFrame, client: AsyncOpenAI) -> pd.DataFrame:
    """
    Fires all judge calls concurrently (capped by semaphore).
    Base and FT tasks are gathered separately so the judge never sees both at once.
    Progress is printed as each individual call completes.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    tracker = UsageTracker()
    total = len(df)

    print(f"\nInitiating scoring for {total} rows ({total * 2} total judge calls)...")
    start_time = time.time()

    # -- Helpers that wrap each task with a progress print on completion --

    async def scored_base(idx: int, row) -> EvaluationResult:
        result = await call_judge_async(client, semaphore, row["base_conversation"], row["opening_question"], tracker)
        print(f"  [BASE {idx+1:>2}/{total}] P:{result.pedagogical_quality} C:{result.correctness} D:{result.domain_adherence}  — {str(row['opening_question'])[:55]}")
        return result

    async def scored_ft(idx: int, row) -> EvaluationResult:
        result = await call_judge_async(client, semaphore, row["ft_conversation"], row["opening_question"], tracker)
        print(f"  [FT   {idx+1:>2}/{total}] P:{result.pedagogical_quality} C:{result.correctness} D:{result.domain_adherence}  — {str(row['opening_question'])[:55]}")
        return result

    rows = list(df.iterrows())

    print(f"\n--- Scoring BASE model ---")
    base_results: List[EvaluationResult] = await asyncio.gather(*[scored_base(i, row) for i, (_, row) in enumerate(rows)])

    print(f"\n--- Scoring FINE-TUNED model ---")
    ft_results: List[EvaluationResult] = await asyncio.gather(*[scored_ft(i, row) for i, (_, row) in enumerate(rows)])

    # Map structured results back into the DataFrame
    for dim in SCORE_DIMENSIONS:
        df[f"base_{dim}"] = [getattr(r, dim) for r in base_results]
        df[f"ft_{dim}"]   = [getattr(r, dim) for r in ft_results]

    df["base_reasoning"] = [r.reasoning for r in base_results]
    df["ft_reasoning"]   = [r.reasoning for r in ft_results]

    duration = time.time() - start_time
    print(f"\nScoring completed in {duration:.2f}s")
    print(f"Total tokens used: {tracker.input_tokens + tracker.output_tokens:,}")
    print(f"Estimated cost: ${tracker.get_total_cost():.4f}")

    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_summary(df: pd.DataFrame) -> dict:
    """
    Computes mean and std dev per dimension.
    dropna() ensures failed calls (None) are excluded from all statistics.
    """
    summary = {}
    for dim in SCORE_DIMENSIONS:
        b_series = pd.to_numeric(df[f"base_{dim}"], errors="coerce").dropna()
        f_series = pd.to_numeric(df[f"ft_{dim}"],   errors="coerce").dropna()

        b_mean, b_std = b_series.mean(), b_series.std()
        f_mean, f_std = f_series.mean(), f_series.std()

        summary[dim] = {
            "base_mean": round(b_mean, 2) if not np.isnan(b_mean) else 0.0,
            "base_std":  round(b_std,  2) if not np.isnan(b_std)  else 0.0,
            "ft_mean":   round(f_mean, 2) if not np.isnan(f_mean) else 0.0,
            "ft_std":    round(f_std,  2) if not np.isnan(f_std)  else 0.0,
            "delta":     round(f_mean - b_mean, 2) if not (np.isnan(f_mean) or np.isnan(b_mean)) else 0.0,
        }
    return summary


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_score(val) -> str:
    """Safely format a score cell: returns '-' for None/NaN, otherwise the integer."""
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "-"
        return str(int(val))
    except (TypeError, ValueError):
        return "-"


def generate_text_report(df: pd.DataFrame, summary: dict) -> str:
    lines = ["LLM-AS-A-JUDGE EVALUATION REPORT", "=" * 85]

    # Aggregate table with std dev
    header = f"{'Dimension':<20} | {'Base Mean (±std)':<20} | {'FT Mean (±std)':<20} | {'Delta':<8}"
    lines.append(header)
    lines.append("-" * 85)

    for dim, vals in summary.items():
        label     = dim.replace("_", " ").title()
        base_str  = f"{vals['base_mean']} (±{vals['base_std']})"
        ft_str    = f"{vals['ft_mean']} (±{vals['ft_std']})"
        delta_val = vals["delta"]
        delta_str = f"{'+' if delta_val > 0 else ''}{delta_val}"
        lines.append(f"{label:<20} | {base_str:<20} | {ft_str:<20} | {delta_str:<8}")

    lines.append("=" * 85)

    # Per-conversation score table
    lines.append("\nPER-CONVERSATION SCORES")
    lines.append(f"{'QID':<5} {'B_P':>4} {'FT_P':>5} {'B_C':>4} {'FT_C':>5} {'B_D':>4} {'FT_D':>5}  Opening question")
    lines.append("-" * 100)

    for _, row in df.iterrows():
        lines.append(
            f"{int(row['question_id']):<5}"
            f"{_fmt_score(row.get('base_pedagogical_quality')):>4} "
            f"{_fmt_score(row.get('ft_pedagogical_quality')):>5}"
            f"{_fmt_score(row.get('base_correctness')):>4} "
            f"{_fmt_score(row.get('ft_correctness')):>5}"
            f"{_fmt_score(row.get('base_domain_adherence')):>4} "
            f"{_fmt_score(row.get('ft_domain_adherence')):>5}  "
            f"{str(row['opening_question'])[:55]}"
        )

    lines.append("\nB = Base   FT = Fine-tuned   P = Pedagogical   C = Correctness   D = Domain Adherence")

    # Judge reasoning per conversation
    lines.append("\nJUDGE REASONING PER CONVERSATION")
    lines.append("")
    for _, row in df.iterrows():
        lines.append(f"Q{int(row['question_id'])}: {str(row['opening_question'])[:70]}")
        lines.append(f"  Base      : {row.get('base_reasoning', '-')}")
        lines.append(f"  Fine-tuned: {row.get('ft_reasoning',   '-')}")
        lines.append("")

    # Side-by-side conversations
    lines.append("SIDE-BY-SIDE CONVERSATIONS")
    lines.append("")
    for _, row in df.iterrows():
        lines.append("=" * 72)
        lines.append(f"Question {int(row['question_id'])}: {row['opening_question']}")
        lines.append("=" * 72)

        lines.append("\n--- BASE MODEL ---")
        lines.append(
            f"Scores: P={_fmt_score(row.get('base_pedagogical_quality'))}  "
            f"C={_fmt_score(row.get('base_correctness'))}  "
            f"D={_fmt_score(row.get('base_domain_adherence'))}"
        )
        lines.append(f"Reasoning: {row.get('base_reasoning', '-')}")
        lines.append("")
        lines.append(str(row["base_conversation"]))

        lines.append("\n--- FINE-TUNED MODEL ---")
        lines.append(
            f"Scores: P={_fmt_score(row.get('ft_pedagogical_quality'))}  "
            f"C={_fmt_score(row.get('ft_correctness'))}  "
            f"D={_fmt_score(row.get('ft_domain_adherence'))}"
        )
        lines.append(f"Reasoning: {row.get('ft_reasoning', '-')}")
        lines.append("")
        lines.append(str(row["ft_conversation"]))
        lines.append("")

    report = "\n".join(lines)
    print("\n" + report)
    return report


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_aggregate_results(summary: dict, output_path: Path) -> None:
    """Bar chart with std dev error bars — average score per dimension."""
    base_means = [summary[d]["base_mean"] for d in SCORE_DIMENSIONS]
    base_std   = [summary[d]["base_std"]  for d in SCORE_DIMENSIONS]
    ft_means   = [summary[d]["ft_mean"]   for d in SCORE_DIMENSIONS]
    ft_std     = [summary[d]["ft_std"]    for d in SCORE_DIMENSIONS]

    x     = np.arange(len(SCORE_DIMENSIONS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, base_means, width, yerr=base_std, label="Base Model",       color="#6c8ebf", capsize=5, alpha=0.8)
    ax.bar(x + width / 2, ft_means,   width, yerr=ft_std,   label="Fine-Tuned Model", color="#82b366", capsize=5, alpha=0.8)

    ax.set_ylabel("Average Score (1–5)")
    ax.set_title("Model Performance Comparison (Mean ± Std Dev)")
    ax.set_xticks(x)
    ax.set_xticklabels(DIMENSION_LABELS)
    ax.set_ylim(0, 5.8)
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Chart saved: {output_path}")


def plot_score_trends(df: pd.DataFrame, output_path: Path) -> None:
    """Line chart — per-question score for each dimension."""
    question_ids = df["question_id"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, dim, label in zip(axes, SCORE_DIMENSIONS, DIMENSION_LABELS):
        base_series = pd.to_numeric(df[f"base_{dim}"], errors="coerce").tolist()
        ft_series   = pd.to_numeric(df[f"ft_{dim}"],   errors="coerce").tolist()

        ax.plot(question_ids, base_series, marker="o", label="Base",        color="#6c8ebf", linewidth=1.5)
        ax.plot(question_ids, ft_series,   marker="s", label="Fine-tuned",  color="#82b366", linewidth=1.5)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Question ID", fontsize=9)
        ax.set_ylabel("Score (1–5)", fontsize=9)
        ax.set_ylim(0, 5.5)
        ax.set_xticks(question_ids)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Score per question: Base vs Fine-tuned", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart saved: {output_path}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

async def main():
    if not OPENAI_API_KEY:
        sys.exit(
            "Error: OPENAI_API_KEY not found.\n"
            f"Expected .env at: {ROOT_DIR / '.env'}\n"
            "Make sure the file exists and contains OPENAI_API_KEY=<your-key>"
        )

    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    # 1. Load CSV
    try:
        df = pd.read_csv(INPUT_CSV_PATH)
    except FileNotFoundError:
        sys.exit(f"CSV not found at: {INPUT_CSV_PATH}")
    except Exception as e:
        sys.exit(f"Failed to read CSV: {e}")

    required = {"opening_question", "base_conversation", "ft_conversation"}
    missing  = required - set(df.columns)
    if missing:
        sys.exit(f"CSV is missing required columns: {missing}")

    if "question_id" not in df.columns:
        df.insert(0, "question_id", range(1, len(df) + 1))

    print(f"Loaded {len(df)} conversations from {INPUT_CSV_PATH}")

    # 2. Score (async + structured outputs)
    df = await score_all_conversations_async(df, client)

    # 3. Analyze
    summary = compute_summary(df)
    report  = generate_text_report(df, summary)

    # 4. Save outputs (all go to project root, next to the input CSV)
    df.to_csv(OUTPUT_DIR / "evaluation_detailed_results.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "evaluation_report.txt").write_text(report, encoding="utf-8")

    plot_aggregate_results(summary, OUTPUT_DIR / "evaluation_chart.png")
    plot_score_trends(df,           OUTPUT_DIR / "score_trends.png")

    print(f"\nDone. All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
