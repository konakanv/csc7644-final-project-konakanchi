"""Utility functions for extracting and cleaning PDF text"""

import re

import fitz


def extract_pages_from_pdf(pdf_path: str):
    """
    Extract text from a PDF file page by page

    Args:
        pdf_path: Path to the PDF file
    Returns:
        list: A list where each item contains the page number and extracted text for that page
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        pages.append({
            "page_number": page_num,
            "text": page.get_text()
        })

    doc.close()
    return pages


def extract_text_from_pages(pages):
    """
    Combine page-level extracted text into one full paper text string

    Args:
        pages: List of page dictionaries produced by extract_pages_from_pdf

    Returns:
        str: Full extracted text with page markers
    """
    parts = []

    for page in pages:
        parts.append(
            f"\n--- Page {page['page_number']} ---\n{page['text']}"
        )

    return "\n".join(parts)


def extract_first_page_text(pages):
    """
    Return the text extracted from the first page of a PDF

    Args:
        pages: List of page dictionaries

    Returns:
        str: First page text, or an empty string if no pages exist
    """
    if not pages:
        return ""

    return pages[0]["text"].strip()


def clean_text(text: str) -> str:
    """
    Normalize whitespace and line breaks in extracted PDF text

    Args:
        text: Raw extracted text

    Returns:
        str: Cleaned text with excessive whitespace removed
    """
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"\n +", "\n", text)

    return text.strip()


def guess_title_from_first_page(first_page_text: str) -> str:
    """
    Guess a paper title from the first page text

    The function scans early lines from the first page and excludes common
    metadata lines such as abstract labels, author labels, DOI lines, and URLs
    Args:
        first_page_text: Text extracted from the first page
    Returns:
        str: Identifies the title
    """
    lines = [
        line.strip()
        for line in first_page_text.splitlines()
        if line.strip()
    ]

    candidates = []

    for line in lines[:20]:
        lower = line.lower()

        if len(line) < 5:
            continue

        if lower.startswith((
            "abstract",
            "keywords",
            "author",
            "authors",
            "introduction",
            "volume",
            "issn",
            "doi",
            "article history",
            "submitted",
            "revised",
            "accepted",
        )):
            continue

        if "@" in line or lower.startswith("http"):
            continue

        candidates.append(line)

    if not candidates:
        return "Not clearly stated"

    return max(candidates[:8], key=len)