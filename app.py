"""Streamlit application for RAG-based research paper summarization"""

import json

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import (
    DATA_DIR,
    OUTPUT_DIR,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
    OUTPUT_COLUMNS,
)
from src.pdf_utils import (
    extract_pages_from_pdf,
    extract_text_from_pages,
    extract_first_page_text,
    guess_title_from_first_page,
    clean_text,
)
from src.chunking import chunk_pages
from src.rag_index import PaperRAGIndex
from src.summarizer import summarize_paper_from_rag, summarize_paper_baseline
from src.comparator import build_comparison_table, build_comparison_narrative
from src.evaluator import (
    evaluate_rag_vs_baseline,
    retrieval_quality_table,
    retrieval_debug_table,
)

load_dotenv()


def build_chunks_debug_table(paper_records):
    """
    Build a table showing all chunks created for each uploaded paper

    Args:
        paper_records: List of processed paper dictionaries
    Returns:
        pandas.DataFrame: Table containing chunk IDs, pages, section labels, word ranges, and short text previews
    """
    rows = []

    for paper in paper_records:
        for chunk in paper["chunks"]:
            text = chunk["text"]
            preview = text[:300] + "..." if len(text) > 300 else text

            rows.append({
                "paper_name": paper["paper_name"],
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk.get("page_number"),
                "section": chunk.get("section"),
                "start_word": chunk.get("start_word"),
                "end_word": chunk.get("end_word"),
                "preview": preview,
            })

    return pd.DataFrame(rows)


def build_section_events_table(paper_records):
    """
    Build a table showing detected section headings for each paper
    Args:
        paper_records: List of processed paper dictionaries
    Returns:
        pandas.DataFrame: Table containing detected headings, normalized headings, page numbers, and assigned section labels
    """
    rows = []

    for paper in paper_records:
        for event in paper.get("section_events", []):
            rows.append({
                "paper_name": paper["paper_name"],
                "page_number": event.get("page_number"),
                "detected_section": event.get("section"),
                "matched_heading": event.get("heading"),
                "normalized_heading": event.get("normalized_heading"),
            })

    return pd.DataFrame(rows)


def build_extraction_stats_table(paper_records):
    """
    Build a high-level processing summary for uploaded papers

    Args:
        paper_records: List of processed paper dictionaries

    Returns:
        pandas.DataFrame: Table summarizing page count, extracted character count, number of chunks, number of detected headings, and sections found
    """
    rows = []

    for paper in paper_records:
        sections = [chunk.get("section", "unknown") for chunk in paper["chunks"]]

        rows.append({
            "paper_name": paper["paper_name"],
            "pages": len(paper["pages"]),
            "characters_extracted": len(paper["raw_text"]),
            "chunks_created": len(paper["chunks"]),
            "section_headings_detected": len(paper.get("section_events", [])),
            "sections_found": ", ".join(sorted(set(sections))),
        })

    return pd.DataFrame(rows)


def build_retrieved_chunks_debug_table(paper_name, retrieved_chunks_by_paper):
    """
    Build a table showing retrieved chunks for one selected paper

    Args:
        paper_name: Name of the paper selected in the UI
        retrieved_chunks_by_paper: Dictionary of retrieved chunks grouped by paper name and summary section

    Returns:
        pandas.DataFrame: Table containing retrieval rank, page, section, scores, and chunk preview
    """
    section_contexts = retrieved_chunks_by_paper.get(paper_name, {})
    rows = []

    for field, chunks in section_contexts.items():
        for rank, chunk in enumerate(chunks, start=1):
            text = chunk["text"]
            preview = text[:300] + "..." if len(text) > 300 else text

            rows.append({
                "summary_section": field,
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk.get("page_number"),
                "section": chunk.get("section"),
                "combined_score": round(chunk.get("score", 0), 3),
                "dense_score": round(chunk.get("dense_score", 0), 3),
                "bm25_score": round(chunk.get("bm25_score", 0), 3),
                "section_boost": round(chunk.get("section_boost", 0), 3),
                "preview": preview,
            })

    return pd.DataFrame(rows)


st.set_page_config(
    page_title="Research Paper RAG System",
    layout="wide"
)

st.title("RAG-Based Research Paper Summarizer and Comparator")

st.write(
    "Step 1 extracts text, detects sections, and creates chunks "
    "After reviewing those outputs, Step 2 generates RAG and baseline summaries"
)

tab_upload, tab_compare, tab_debug, tab_eval = st.tabs(
    ["Upload & Processing", "Compare Papers", "Debug Retrieval", "Evaluation"]
)

with tab_upload:
    st.subheader("Step 1: Upload Papers and Process Text")

    uploaded_files = st.file_uploader(
        "Upload 1–5 PDF papers",
        type=["pdf"],
        accept_multiple_files=True
    )

    max_files = 5

    if uploaded_files and len(uploaded_files) > max_files:
        st.warning(f"Please upload at most {max_files} PDFs.")

    if uploaded_files and len(uploaded_files) <= max_files:
        if st.button("Extract Text"):
            with st.spinner(
                "Extracting text, detecting sections, and creating chunks..."
            ):
                paper_records = []

                for uploaded_file in uploaded_files:
                    file_path = DATA_DIR / uploaded_file.name

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.read())

                    pages = extract_pages_from_pdf(str(file_path))
                    raw_text = extract_text_from_pages(pages)
                    first_page_text = extract_first_page_text(pages)
                    title_hint = guess_title_from_first_page(first_page_text)
                    cleaned_text = clean_text(raw_text)

                    debug_dir = OUTPUT_DIR / "debug" / file_path.stem

                    chunks, section_events = chunk_pages(
                        pages=pages,
                        chunk_size_words=CHUNK_SIZE_WORDS,
                        overlap_words=CHUNK_OVERLAP_WORDS,
                        debug_dir=debug_dir,
                    )

                    paper_records.append({
                        "paper_name": uploaded_file.name,
                        "file_path": str(file_path),
                        "pages": pages,
                        "raw_text": raw_text,
                        "first_page_text": first_page_text,
                        "title_hint": title_hint,
                        "cleaned_text": cleaned_text,
                        "chunks": chunks,
                        "section_events": section_events,
                    })

                st.session_state["paper_records"] = paper_records

                # Clear old outputs when a new set of papers is processed
                for key in [
                    "rag_summaries",
                    "baseline_summaries",
                    "retrieved_chunks_by_paper",
                    "rag_index_built",
                ]:
                    if key in st.session_state:
                        del st.session_state[key]

            st.success(
                "Extraction, section detection, and chunking complete"
                "Review the tables below before generating summaries"
            )

    if "paper_records" in st.session_state:
        st.markdown("### Processing Summary")
        stats_df = build_extraction_stats_table(st.session_state["paper_records"])
        st.dataframe(stats_df, width="stretch")

        st.markdown("### Detected Section Headings")
        section_events_df = build_section_events_table(
            st.session_state["paper_records"]
        )
        st.dataframe(section_events_df, width="stretch")

        st.markdown("### Chunks Created")
        chunks_df = build_chunks_debug_table(st.session_state["paper_records"])
        st.dataframe(chunks_df, width="stretch")

        st.info(
            "Output files are saved under outputs/debug/<paper_name>/ as extracted_text.txt, section_detection.txt, and chunks_debug.txt"
        )

        st.divider()

        st.subheader("Step 2: Generate Summaries")

        st.write(
            "Generate summaries only after checking that extraction, section detection, and chunking look reasonable"
        )

        if st.button("Generate RAG and Baseline Summaries"):
            with st.spinner("Building retrieval index and generating summaries..."):
                rag_index = PaperRAGIndex()
                rag_index.build(st.session_state["paper_records"])

                rag_summaries = []
                baseline_summaries = []
                retrieved_chunks_by_paper = {}

                for paper in st.session_state["paper_records"]:
                    rag_summary, retrieved_chunks = summarize_paper_from_rag(
                        paper_name=paper["paper_name"],
                        first_page_text=paper["first_page_text"],
                        title_hint=paper["title_hint"],
                        rag_index=rag_index,
                    )

                    baseline_summary = summarize_paper_baseline(
                        paper_name=paper["paper_name"],
                        full_text=paper["cleaned_text"],
                    )

                    rag_summaries.append(rag_summary)
                    baseline_summaries.append(baseline_summary)
                    retrieved_chunks_by_paper[paper["paper_name"]] = retrieved_chunks

                st.session_state["rag_summaries"] = rag_summaries
                st.session_state["baseline_summaries"] = baseline_summaries
                st.session_state["retrieved_chunks_by_paper"] = (
                    retrieved_chunks_by_paper
                )
                st.session_state["rag_index_built"] = True

                with open(
                    OUTPUT_DIR / "rag_summaries.json",
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(rag_summaries, f, indent=2, ensure_ascii=False)

                with open(
                    OUTPUT_DIR / "baseline_summaries.json",
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(baseline_summaries, f, indent=2, ensure_ascii=False)

            st.success("Summaries generated successfully.")

    if "rag_summaries" in st.session_state:
        st.subheader("RAG Summaries")
        rag_df = pd.DataFrame(st.session_state["rag_summaries"])
        rag_df = rag_df[[col for col in OUTPUT_COLUMNS if col in rag_df.columns]]
        st.dataframe(rag_df, width="stretch")

        st.subheader("Baseline No-RAG Summaries")
        baseline_df = pd.DataFrame(st.session_state["baseline_summaries"])
        baseline_df = baseline_df[
            [col for col in OUTPUT_COLUMNS if col in baseline_df.columns]
        ]
        st.dataframe(baseline_df, width="stretch")

with tab_compare:
    st.subheader("Compare Two Papers")

    if "rag_summaries" not in st.session_state:
        st.info("Generate summaries first in the Upload & Processing tab.")
    else:
        paper_names = [
            paper["paper_name"]
            for paper in st.session_state["rag_summaries"]
        ]

        if len(paper_names) < 2:
            st.info("Upload at least two papers to compare.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                paper_a = st.selectbox(
                    "Select Paper 1",
                    paper_names,
                    index=0,
                    key="compare_paper_a"
                )

            with col2:
                paper_b = st.selectbox(
                    "Select Paper 2",
                    paper_names,
                    index=1,
                    key="compare_paper_b"
                )

            if paper_a == paper_b:
                st.info("Please select two different papers.")
            else:
                summary_a = next(
                    paper for paper in st.session_state["rag_summaries"]
                    if paper["paper_name"] == paper_a
                )

                summary_b = next(
                    paper for paper in st.session_state["rag_summaries"]
                    if paper["paper_name"] == paper_b
                )

                st.subheader("Section-by-Section Comparison")
                comparison_df = build_comparison_table(summary_a, summary_b)
                st.dataframe(comparison_df, width="stretch")

                if st.button("Generate Narrative Comparison"):
                    with st.spinner("Generating narrative comparison..."):
                        narrative = build_comparison_narrative(summary_a, summary_b)

                    st.subheader("Narrative Comparison")
                    st.write(narrative)

with tab_debug:
    st.subheader("Debug Retrieval")

    if "paper_records" not in st.session_state:
        st.info("Process papers first to view debug information.")
    else:
        st.markdown("### Detected Section Headings")
        section_events_df = build_section_events_table(
            st.session_state["paper_records"]
        )
        st.dataframe(section_events_df, width="stretch")

        st.markdown("### All Chunks by Paper")
        chunks_df = build_chunks_debug_table(st.session_state["paper_records"])
        st.dataframe(chunks_df, width="stretch")

        if "retrieved_chunks_by_paper" not in st.session_state:
            st.info("Generate summaries first to inspect retrieved chunks.")
        else:
            st.markdown("### Retrieved Chunks by Paper")

            debug_paper_names = [
                paper["paper_name"]
                for paper in st.session_state["paper_records"]
            ]

            selected_debug_paper = st.selectbox(
                "Select a paper to inspect retrieved chunks",
                debug_paper_names,
                key="debug_paper_select"
            )

            retrieved_df = build_retrieved_chunks_debug_table(
                selected_debug_paper,
                st.session_state["retrieved_chunks_by_paper"]
            )

            st.dataframe(retrieved_df, width="stretch")

with tab_eval:
    st.subheader("Evaluation")

    if "rag_summaries" not in st.session_state:
        st.info("Generate summaries first before running evaluation.")
    else:
        st.write(
            "This evaluates RAG vs baseline summaries using LLM-as-a-judge metrics "
            "and retrieval quality using hybrid retrieval scores."
        )

        if st.button("Run Evaluation"):
            with st.spinner("Evaluating summaries and retrieval quality..."):
                eval_df = evaluate_rag_vs_baseline(
                    paper_records=st.session_state["paper_records"],
                    rag_summaries=st.session_state["rag_summaries"],
                    baseline_summaries=st.session_state["baseline_summaries"],
                    retrieved_chunks_by_paper=st.session_state[
                        "retrieved_chunks_by_paper"
                    ],
                )

                retrieval_df = retrieval_quality_table(
                    st.session_state["retrieved_chunks_by_paper"]
                )

                debug_df = retrieval_debug_table(
                    st.session_state["retrieved_chunks_by_paper"]
                )

                eval_df.to_csv(
                    OUTPUT_DIR / "summary_quality_evaluation.csv",
                    index=False
                )

                retrieval_df.to_csv(
                    OUTPUT_DIR / "retrieval_quality_evaluation.csv",
                    index=False
                )

                debug_df.to_csv(
                    OUTPUT_DIR / "retrieval_debug_scores.csv",
                    index=False
                )

            st.markdown("### Summary Quality Evaluation")
            st.dataframe(eval_df, width="stretch")

            st.markdown("### Retrieval Quality Evaluation")
            st.dataframe(retrieval_df, width="stretch")

            st.success(
                "Evaluation files saved:\n"
                "- outputs/summary_quality_evaluation.csv\n"
                "- outputs/retrieval_quality_evaluation.csv\n"
                "- outputs/retrieval_debug_scores.csv"
            )