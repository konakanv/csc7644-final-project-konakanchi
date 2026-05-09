"""Section detection and chunking utilities for extracted PDF text"""

import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from src.config import SECTION_ALIASES


MAJOR_SECTION_KEYWORDS = {
    "abstract",
    "introduction",
    "overview",
    "background",
    "literature review",
    "related work",
    "method",
    "methods",
    "methodology",
    "material and methods",
    "materials and methods",
    "data",
    "results",
    "results and discussion",
    "discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "limitations of the findings",
    "practical value",
    "practical value of the paper",
    "directions for future research",
    "future research",
    "references",
    "bibliography",
    "works cited",
    "declaration of conflict of interest",
    "conflict of interest",
    "conflicts of interest",
    "acknowledgements",
    "acknowledgments",
    "ethical approval",
    "ethical consideration",
    "ethical considerations",
}


def normalize_heading(line: str) -> str:
    """
    Normalize a potential section heading. This removes numeric prefixes, roman numeral prefixes, extra punctuation, repeated whitespace, and converts the text to lowercase.

    Args:
        line: Raw heading candidate
    Returns:
        str: Normalized heading text
    """
    line = line.strip().lower()
    line = re.sub(r"^\d+(\.\d+)*\.?\s*", "", line)
    line = re.sub(r"^[ivxlcdm]+\.?\s+", "", line)
    line = line.strip(" .:-–—")
    line = re.sub(r"\s+", " ", line)
    return line


def split_inline_abstract(line: str):
    """
    Detect abstract headings that appear on the same line as the abstract text

    Args:
        line: Raw text line.
    Returns:
        tuple: ("ABSTRACT", remaining_text) if an inline abstract is found otherwise (None, original_line).
    """
    match = re.match(r"^\s*abstract[\.:]\s*(.+)$", line, flags=re.IGNORECASE)

    if match:
        return "ABSTRACT", match.group(1).strip()
    return None, line


def looks_like_major_heading(line: str) -> bool:
    """
    Decide whether a text line is likely to be a major academic section heading

    Args:
        line: Raw text line.
    Returns:
        bool: True if the line looks like a major heading; otherwise False
    """
    stripped = line.strip()

    if not stripped:
        return False

    lower = stripped.lower()

    if lower.startswith(("figure ", "fig. ", "table ", "exhibit ", "box ")):
        return False

    if len(stripped) > 120:
        return False

    words = stripped.split()

    if len(words) > 12:
        return False

    normalized = normalize_heading(stripped)

    if normalized in MAJOR_SECTION_KEYWORDS:
        return True

    # Numbered headings such as "3.1 Participants" are common in papers
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Za-z]", stripped):
        return True

    if stripped.isupper() and len(words) <= 8:
        return True

    return False


def canonical_section_from_heading(line: str) -> Optional[str]:
    """
    Map a heading candidate to a canonical section name

    Args:
        line: Raw heading candidate
    Returns:
        Optional[str]: Canonical section name such as "methods" or "results", or None if no section match is found
    """
    if not looks_like_major_heading(line):
        return None

    normalized = normalize_heading(line)

    for canonical, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_heading(alias)

            if normalized == normalized_alias:
                return canonical

            if normalized.startswith(normalized_alias + " "):
                return canonical

    return None


def clean_page_noise(line: str) -> bool:
    """
    Identify page headers, footers, page numbers, and other noise lines

    Args:
        line: Raw text line.

    Returns:
        bool: True if the line should be ignored during chunking
    """
    stripped = line.strip()
    lower = stripped.lower()

    if not stripped:
        return True

    if re.fullmatch(r"\d+", stripped):
        return True

    if "volume" in lower and "number" in lower:
        return True

    if "issn" in lower:
        return True

    return False


def save_extracted_text_debug(pages: List[Dict], output_path: Path) -> None:
    """
    Save extracted text page by page for debugging

    Args:
        pages: List of page dictionaries
        output_path: Destination text file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for page in pages:
            f.write("\n")
            f.write("=" * 90 + "\n")
            f.write(f"PAGE {page['page_number']}\n")
            f.write("=" * 90 + "\n\n")
            f.write(page.get("text", ""))
            f.write("\n\n")


def save_section_detection_debug(
    section_events: List[Dict],
    output_path: Path
) -> None:
    """
    Save detected section transitions for debugging

    Args:
        section_events: List of detected section heading events
        output_path: Destination text file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("SECTION DETECTION LOG\n")
        f.write("=" * 90 + "\n\n")

        if not section_events:
            f.write("No section headings were detected\n")
            return

        for event in section_events:
            f.write(
                f"Page {event['page_number']} | "
                f"Detected Section: {event['section']}\n"
            )
            f.write(f"Matched Heading: {event['heading']}\n")
            f.write(f"Normalized Heading: {event['normalized_heading']}\n")
            f.write("-" * 90 + "\n")


def save_chunks_debug(chunks: List[Dict], output_path: Path) -> None:
    """
    Save all created chunks with metadata and text preview

    Args:
        chunks: List of chunk dictionaries
        output_path: Destination text file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write("\n")
            f.write("=" * 100 + "\n")
            f.write(
                f"CHUNK {chunk['chunk_id']} | "
                f"PAGE {chunk['page_number']} | "
                f"SECTION {chunk['section']}\n"
            )
            f.write(
                f"WORDS {chunk['start_word']} - "
                f"{chunk['end_word']}\n"
            )
            f.write("=" * 100 + "\n\n")
            f.write(chunk["text"])
            f.write("\n\n")


def chunk_pages(
    pages: List[Dict],
    chunk_size_words: int = 500,
    overlap_words: int = 80,
    debug_dir: Optional[Path] = None
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split extracted PDF pages into overlapping chunks with section labels

    The function detects major academic section headings, records section transitions, assigns section labels to text blocks, and creates overlapping word-based chunks

    Args:
        pages: List of dictionaries containing page number and extracted text
        chunk_size_words: Maximum number of words per chunk
        overlap_words: Number of overlapping words between adjacent chunks
        debug_dir: Optional directory where debug files are saved

    Returns:
        tuple: A pair containing:
            chunks: List of chunk dictionaries
            section_events: List of detected section heading events
    """
    chunks = []
    section_events = []

    chunk_id = 0
    current_section = "unknown"

    for page in pages:
        page_number = page["page_number"]
        lines = page["text"].splitlines()

        section_blocks = []
        current_block_lines = []

        for line in lines:
            stripped = line.strip()

            if clean_page_noise(stripped):
                continue

            heading, remaining_text = split_inline_abstract(stripped)

            if heading:
                if current_block_lines:
                    section_blocks.append({
                        "section": current_section,
                        "text": " ".join(current_block_lines),
                    })
                    current_block_lines = []

                current_section = "abstract"

                section_events.append({
                    "page_number": page_number,
                    "heading": heading,
                    "normalized_heading": "abstract",
                    "section": current_section,
                })

                if remaining_text:
                    current_block_lines.append(remaining_text)

                continue

            detected = canonical_section_from_heading(stripped)

            if detected:
                if current_block_lines:
                    section_blocks.append({
                        "section": current_section,
                        "text": " ".join(current_block_lines),
                    })
                    current_block_lines = []

                current_section = detected

                section_events.append({
                    "page_number": page_number,
                    "heading": stripped,
                    "normalized_heading": normalize_heading(stripped),
                    "section": current_section,
                })

                continue

            current_block_lines.append(stripped)

        if current_block_lines:
            section_blocks.append({
                "section": current_section,
                "text": " ".join(current_block_lines),
            })

        for block in section_blocks:
            words = block["text"].split()

            if not words:
                continue

            start = 0

            while start < len(words):
                end = min(start + chunk_size_words, len(words))
                chunk_body = " ".join(words[start:end])

                section_label = block["section"]

                # Page-one unknown text before introduction is usually abstract
                if page_number == 1 and section_label == "unknown":
                    section_label = "abstract"

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_body,
                    "page_number": page_number,
                    "section": section_label,
                    "start_word": start,
                    "end_word": end,
                })

                chunk_id += 1

                if end == len(words):
                    break

                start = max(end - overlap_words, 0)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        save_extracted_text_debug(
            pages,
            debug_dir / "extracted_text.txt"
        )

        save_section_detection_debug(
            section_events,
            debug_dir / "section_detection.txt"
        )

        save_chunks_debug(
            chunks,
            debug_dir / "chunks_debug.txt"
        )

    return chunks, section_events