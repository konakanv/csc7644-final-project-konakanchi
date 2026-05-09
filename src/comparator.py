"""Utilities for comparing structured research paper summaries"""

import pandas as pd

from src.openai_utils import generate_text


COMPARE_FIELDS = [
    "abstract_summary",
    "research_question_or_purpose",
    "methods",
    "data",
    "results_or_findings",
    "discussion_or_implications",
    "limitations",
    "conclusion",
]


def build_comparison_table(
    summary_a: dict,
    summary_b: dict
) -> pd.DataFrame:
    """
    Build a section-by-section comparison table for two paper summaries

    Args:
        summary_a: First structured paper summary
        summary_b: Second structured paper summary

    Returns:
        pandas.DataFrame: Comparison table with one row per summary section
    """
    rows = []

    for field in COMPARE_FIELDS:
        rows.append({
            "section": field,
            summary_a["paper_name"]: summary_a.get(field, "Not available"),
            summary_b["paper_name"]: summary_b.get(field, "Not available"),
        })

    return pd.DataFrame(rows)


def build_comparison_narrative(
    summary_a: dict,
    summary_b: dict
) -> str:
    """
    Generate a short academic narrative comparing two paper summaries

    Args:
        summary_a: First structured paper summary
        summary_b: Second structured paper summary

    Returns:
        str: LLM-generated narrative comparison
    """
    prompt = f"""
You are comparing two academic research paper summaries

Paper 1:
{summary_a}

Paper 2:
{summary_b}

Write a concise academic comparison discussing:
1. Similarities in research focus, data, or methods
2. Differences in methodology, findings, or implications
3. Which paper appears stronger and why

Keep the response under 250 words
""".strip()

    return generate_text(prompt)