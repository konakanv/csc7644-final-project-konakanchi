"""Evaluation utilities for summary quality and retrieval quality"""

import pandas as pd

from src.openai_utils import generate_json


MAX_EVAL_REFERENCE_CHARS = 60000


def format_retrieved_chunks_for_evaluation(section_contexts: dict) -> str:
    """
    Format retrieved RAG chunks as evaluation context

    Args:
        section_contexts: Retrieved chunks grouped by summary section
    Returns:
        str: Formatted retrieved evidence for evaluator prompt
    """
    if not section_contexts:
        return "No retrieved evidence available"

    parts = []

    for summary_section, chunks in section_contexts.items():
        parts.append(f"\n## Retrieved evidence for: {summary_section}")

        for chunk in chunks:
            parts.append(
                f"[Chunk {chunk.get('chunk_id')} | "
                f"Page {chunk.get('page_number')} | "
                f"Section {chunk.get('section')}]\n"
                f"{chunk.get('text', '')}"
            )

    return "\n\n".join(parts)


def build_evaluation_reference(
    reference_text: str,
    retrieved_contexts: dict | None = None
) -> str:
    """
    Build a reference context for LLM-based summary evaluation

    Short papers use the full extracted text. Long papers use selected paper regions plus retrieved RAG evidence so that important middle-section details are not unfairly omitted

    Args:
        reference_text: Cleaned full paper text
        retrieved_contexts: Optional retrieved chunks used by RAG

    Returns:
        str: Evaluation reference text
    """
    reference_text = reference_text.strip()

    if len(reference_text) <= MAX_EVAL_REFERENCE_CHARS:
        return reference_text

    beginning = reference_text[:15000]

    middle_start = max(len(reference_text) // 2 - 10000, 0)
    middle_end = min(len(reference_text) // 2 + 10000, len(reference_text))
    middle = reference_text[middle_start:middle_end]

    ending = reference_text[-15000:]

    retrieved_evidence = format_retrieved_chunks_for_evaluation(
        retrieved_contexts or {}
    )

    return (
        beginning
        + "\n\n[... middle paper sample ...]\n\n"
        + middle
        + "\n\n[... retrieved RAG evidence used for summary generation ...]\n\n"
        + retrieved_evidence
        + "\n\n[... ending paper sample ...]\n\n"
        + ending
    )


def evaluate_summary(
    summary: dict,
    reference_text: str,
    retrieved_contexts: dict | None = None
) -> dict:
    """
    Evaluate one generated summary using LLM-as-a-judge.

    The evaluator scores the summary on accuracy, completeness, groundedness, clarity, and schema fit
    Args:
        summary: Generated summary dictionary
        reference_text: Cleaned paper text used as evaluation evidence
        retrieved_contexts: Optional retrieved chunks for the paper

    Returns:
        dict: Evaluation scores and a brief explanation
    """
    eval_reference = build_evaluation_reference(
        reference_text=reference_text,
        retrieved_contexts=retrieved_contexts,
    )

    prompt = f"""
You are evaluating an academic research paper summary against the original paper evidence.

Evaluate the summary using scores from 1 to 5

Metrics:

accuracy:
Does the summary state correct facts?

completeness:
Does the summary cover the important paper sections, including purpose, methods, data, results, discussion, limitations, and conclusion?

groundedness:
Are the claims supported by the provided paper evidence?

clarity:
Is the summary readable, organized, and understandable?

schema_fit:
Does the summary correctly use the required academic schema?

Scoring guide:
5 = excellent, fully supported, only minor omissions
4 = good, mostly supported, small omissions or minor uncertainty
3 = acceptable, some missing or weakly supported details
2 = weak, several unsupported or incomplete claims
1 = poor, mostly incorrect or unsupported

Important rules:
- Use only the provided evaluation reference
- Do not penalize concise summaries if they capture the key ideas
- Do not penalize missing exact numbers unless the summary makes incorrect numerical claims
- Penalize invented details, unsupported specifics, or misleading interpretations
- If the reference is incomplete, say so in the brief_reason
- Be fair to both RAG and baseline summaries

Return valid JSON only:

{{
  "accuracy": 1,
  "completeness": 1,
  "groundedness": 1,
  "clarity": 1,
  "schema_fit": 1,
  "brief_reason": ""
}}

Evaluation reference:
\"\"\"
{eval_reference}
\"\"\"

Generated summary:
{summary}
""".strip()

    return generate_json(prompt)


def evaluate_rag_vs_baseline(
    paper_records,
    rag_summaries,
    baseline_summaries,
    retrieved_chunks_by_paper=None,
):
    """
    Evaluate RAG summaries against baseline summaries for each paper

    Args:
        paper_records: Processed paper records
        rag_summaries: Summaries generated using RAG
        baseline_summaries: Summaries generated without RAG
        retrieved_chunks_by_paper: Retrieved evidence grouped by paper
    Returns:
        pandas.DataFrame: Evaluation scores for RAG and baseline summaries.
    """
    rows = []

    retrieved_chunks_by_paper = retrieved_chunks_by_paper or {}

    for paper in paper_records:
        paper_name = paper["paper_name"]
        reference_text = paper["cleaned_text"]

        rag_summary = next(
            summary
            for summary in rag_summaries
            if summary["paper_name"] == paper_name
        )

        baseline_summary = next(
            summary
            for summary in baseline_summaries
            if summary["paper_name"] == paper_name
        )

        retrieved_contexts = retrieved_chunks_by_paper.get(paper_name, {})

        rag_eval = evaluate_summary(
            summary=rag_summary,
            reference_text=reference_text,
            retrieved_contexts=retrieved_contexts,
        )

        baseline_eval = evaluate_summary(
            summary=baseline_summary,
            reference_text=reference_text,
            retrieved_contexts=retrieved_contexts,
        )

        rows.append({
            "paper_name": paper_name,
            "method": "RAG",
            **rag_eval,
        })

        rows.append({
            "paper_name": paper_name,
            "method": "Baseline",
            **baseline_eval,
        })

    return pd.DataFrame(rows)


def retrieval_quality_table(retrieved_chunks_by_paper):
    """
    Creates a researcher-friendly retrieval quality table

    Args:
        retrieved_chunks_by_paper: Retrieved chunks grouped by paper and summary section
    Returns:
        pandas.DataFrame: Simplified retrieval quality table
    """
    expected_matches = {
        "abstract_summary": ["abstract", "introduction"],
        "research_question_or_purpose": ["abstract", "introduction"],
        "methods": ["methods"],
        "data": ["data", "methods"],
        "results_or_findings": ["results", "discussion"],
        "discussion_or_implications": ["discussion", "conclusion"],
        "limitations": ["limitations", "discussion", "conclusion"],
        "conclusion": ["conclusion"],
    }

    rows = []

    for paper_name, fields in retrieved_chunks_by_paper.items():
        for field, chunks in fields.items():

            if not chunks:
                rows.append({
                    "paper_name": paper_name,
                    "summary_section": field,
                    "top_chunk_section": "none",
                    "top_chunk_page": "none",
                    "retrieval_quality": "Weak",
                    "average_combined_score": 0,
                    "top_chunk_preview": "",
                })
                continue

            top_chunk = chunks[0]
            top_section = top_chunk.get("section", "unknown")
            acceptable_sections = expected_matches.get(field, [])

            if top_section in acceptable_sections:
                quality = "Excellent"
            elif field == "results_or_findings" and top_section in [
                "discussion",
                "conclusion",
            ]:
                quality = "Good"
            elif field == "discussion_or_implications" and top_section in [
                "results",
                "conclusion",
            ]:
                quality = "Good"
            elif field == "methods" and top_section in ["introduction", "data"]:
                quality = "Moderate"
            else:
                quality = "Weak"

            avg_combined_score = round(
                sum(chunk.get("score", 0) for chunk in chunks) / len(chunks),
                3
            )

            preview = top_chunk.get("text", "")

            if len(preview) > 220:
                preview = preview[:220] + "..."

            rows.append({
                "paper_name": paper_name,
                "summary_section": field,
                "top_chunk_section": top_section,
                "top_chunk_page": top_chunk.get("page_number", "unknown"),
                "retrieval_quality": quality,
                "average_combined_score": avg_combined_score,
                "top_chunk_preview": preview,
            })

    return pd.DataFrame(rows)


def retrieval_debug_table(retrieved_chunks_by_paper):
    """
    Create a detailed technical retrieval debug table

    Args:
        retrieved_chunks_by_paper: Retrieved chunks grouped by paper and summary section
    Returns:
        pandas.DataFrame: Detailed retrieval scores and metadata
    """
    rows = []

    for paper_name, fields in retrieved_chunks_by_paper.items():
        for field, chunks in fields.items():
            for rank, chunk in enumerate(chunks, start=1):

                preview = chunk.get("text", "")

                if len(preview) > 180:
                    preview = preview[:180] + "..."

                rows.append({
                    "paper_name": paper_name,
                    "summary_section": field,
                    "rank": rank,
                    "chunk_id": chunk.get("chunk_id"),
                    "page_number": chunk.get("page_number"),
                    "section": chunk.get("section"),
                    "combined_score": round(chunk.get("score", 0), 3),
                    "dense_score": round(chunk.get("dense_score", 0), 3),
                    "bm25_score": round(chunk.get("bm25_score", 0), 3),
                    "section_boost": round(chunk.get("section_boost", 0), 3),
                    "preview": preview,
                })

    return pd.DataFrame(rows)