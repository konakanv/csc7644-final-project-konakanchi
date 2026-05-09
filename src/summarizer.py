"""Summary generation utilities for RAG and baseline paper summaries"""

from typing import Dict, List, Tuple

from src.config import SUMMARY_FIELDS, RETRIEVAL_TOP_K
from src.openai_utils import generate_json


def format_chunks(chunks: List[dict]) -> str:
    """
    Format retrieved chunks into readable prompt context

    Args:
        chunks: List of retrieved chunk dictionaries
    Returns:
        str: Formatted chunk context for the LLM prompt
    """
    if not chunks:
        return "No retrieved chunks used"

    parts = []

    for chunk in chunks:
        parts.append(
            f"[Chunk {chunk['chunk_id']} | "
            f"Page {chunk.get('page_number')} | "
            f"Section {chunk.get('section')} | "
            f"Combined Score {chunk.get('score', 0):.3f} | "
            f"Dense {chunk.get('dense_score', 0):.3f} | "
            f"BM25 {chunk.get('bm25_score', 0):.3f} | "
            f"Section Boost {chunk.get('section_boost', 0):.2f}]\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(parts)


def build_summary_prompt(
    paper_name: str,
    title_hint: str,
    first_page_text: str,
    section_contexts: Dict[str, List[dict]]
) -> str:
    """
    Build the prompt for generating a structured RAG summary

    Args:
        paper_name: Name of the PDF file
        title_hint: Title guessed from the first page
        first_page_text: Text extracted from the first page
        section_contexts: Retrieved chunks grouped by summary section
    Returns:
        str: Prompt for structured JSON summary generation
    """
    formatted_sections = []

    for field, chunks in section_contexts.items():
        formatted_sections.append(
            f"## {field}\n{format_chunks(chunks)}"
        )

    retrieved_context = "\n\n".join(formatted_sections)

    return f"""
You are an academic research assistant generating a structured research paper summary.

Paper file name:
{paper_name}

Title hint:
{title_hint}

First-page paper context:
\"\"\"
{first_page_text[:4000]}
\"\"\"

Return valid JSON only with this exact schema:

{{
  "title": "",
  "abstract_summary": "",
  "research_question_or_purpose": "",
  "methods": "",
  "data": "",
  "results_or_findings": "",
  "discussion_or_implications": "",
  "limitations": "",
  "conclusion": ""
}}

Instructions:
- Use only evidence from the paper
- Focus on THIS paper only
- Do not invent information
- If information is unclear, write "Not clearly stated"
- Write concise but complete academic summaries
- Use the retrieved evidence for each section
- Use researcher-friendly language
- The "data" field should describe the dataset, sample, participants, materials, corpus, or study setting

Retrieved evidence:
{retrieved_context}
""".strip()


def summarize_paper_from_rag(
    paper_name: str,
    first_page_text: str,
    title_hint: str,
    rag_index
) -> Tuple[Dict, Dict[str, List[dict]]]:
    """
    Generate a structured summary using RAG evidence

    Args:
        paper_name: Name of the paper to summarize
        first_page_text: Text extracted from the first page
        title_hint: Title guessed from the first page
        rag_index: Built PaperRAGIndex instance

    Returns:
        tuple: Generated summary dictionary and retrieved chunks grouped by summary section
    """
    section_contexts = {}

    for field, query in SUMMARY_FIELDS.items():
        results = rag_index.search(
            query=query,
            k=RETRIEVAL_TOP_K,
            paper_name=paper_name,
            summary_field=field,
        )

        section_contexts[field] = results

    prompt = build_summary_prompt(
        paper_name=paper_name,
        title_hint=title_hint,
        first_page_text=first_page_text,
        section_contexts=section_contexts,
    )

    summary = generate_json(prompt)

    if not summary.get("title") or summary["title"] == "Not clearly stated":
        summary["title"] = title_hint

    summary["paper_name"] = paper_name

    return summary, section_contexts


def summarize_paper_baseline(
    paper_name: str,
    full_text: str
) -> Dict:
    """
    Generate a structured summary without retrieval

    This baseline sends a trimmed portion of the paper text directly to the LLM, allowing comparison between RAG and no-RAG summarization

    Args:
        paper_name: Name of the paper
        full_text: Cleaned full paper text

    Returns:
        dict: Generated baseline summary
    """
    trimmed_text = full_text[:22000]

    prompt = f"""
You are summarizing an academic research paper

Paper name:
{paper_name}

Return valid JSON only with this exact schema:

{{
  "title": "",
  "abstract_summary": "",
  "research_question_or_purpose": "",
  "methods": "",
  "data": "",
  "results_or_findings": "",
  "discussion_or_implications": "",
  "limitations": "",
  "conclusion": ""
}}

Instructions:
- Use only the paper text
- Focus on THIS paper only
- Do not invent information
- If information is unclear, write "Not clearly stated"
- Keep summaries concise but academically meaningful
- The "data" field should describe the dataset, sample, participants, materials, corpus, or study setting

Paper text:
\"\"\"
{trimmed_text}
\"\"\"
""".strip()

    summary = generate_json(prompt)
    summary["paper_name"] = paper_name

    return summary