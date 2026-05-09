"""Configuration settings for the research paper RAG application"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-5.2"

CHUNK_SIZE_WORDS = 500
CHUNK_OVERLAP_WORDS = 80
RETRIEVAL_TOP_K = 8

DENSE_WEIGHT = 0.55
BM25_WEIGHT = 0.15
SECTION_WEIGHT = 0.30


SECTION_ALIASES = {
    "abstract": [
        "abstract", "summary", "synopsis", "executive summary"
    ],
    "introduction": [
        "introduction", "intro", "overview", "motivation",
        "problem statement", "research problem", "purpose",
        "aim", "objective", "objectives", "research question",
        "research questions"
    ],
    "related_work": [
        "related work", "literature review", "background",
        "theoretical background", "prior work", "previous work",
        "existing work"
    ],
    "methods": [
        "methods", "method", "methodology", "material and methods",
        "materials and methods", "study design", "research design",
        "experimental design", "experimental setup", "approach",
        "procedure", "procedures", "data collection", "analysis",
        "statistical analysis", "implementation", "system design"
    ],
    "data": [
        "data", "dataset", "datasets", "sample", "participants",
        "study population", "subjects", "respondents", "materials",
        "corpus", "data source", "data sources", "setting",
        "study context", "sampling", "sampling technique"
    ],
    "results": [
        "results", "findings", "results and discussion",
        "analysis results", "experimental results",
        "evaluation results", "outcomes", "performance",
        "observations"
    ],
    "discussion": [
        "discussion", "discussion and implications",
        "implications", "interpretation", "recommendations",
        "practical implications", "theoretical implications",
        "practical value", "practical value of the paper"
    ],
    "limitations": [
        "limitations", "study limitations",
        "limitations of the findings", "constraints",
        "threats to validity", "future work",
        "limitations and future work"
    ],
    "conclusion": [
        "conclusion", "conclusions", "summary and conclusion",
        "concluding remarks", "final remarks"
    ],
    "references": [
        "references", "bibliography", "works cited"
    ],
    "funding": [
        "funding", "funding statement"
    ],
    "conflict_of_interest": [
        "conflict of interest", "conflicts of interest",
        "competing interests", "declaration of conflict of interest"
    ],
    "acknowledgements": [
        "acknowledgements", "acknowledgments"
    ],
    "ethical_approval": [
        "ethical approval", "ethics statement", "ethics approval",
        "ethical consideration", "ethical considerations"
    ],
}


BAD_RETRIEVAL_SECTIONS = {
    "references",
    "funding",
    "conflict_of_interest",
    "acknowledgements",
    "ethical_approval",
}


SUMMARY_FIELDS = {
    "abstract_summary": (
        "Summarize the abstract and overall focus of this paper."
    ),
    "research_question_or_purpose": (
        "What is the main research question, purpose, objective, motivation, "
        "or problem addressed by this paper?"
    ),
    "methods": (
        "What methods, methodology, study design, research approach, framework, "
        "or analysis procedure does this paper use?"
    ),
    "data": (
        "What data, dataset, sample, participants, study population, materials, "
        "corpus, setting, or study context does this paper use?"
    ),
    "results_or_findings": (
        "What are the main results, findings, outcomes, or evidence reported in this paper?"
    ),
    "discussion_or_implications": (
        "What discussion points, implications, interpretations, recommendations, "
        "or practical significance does this paper present?"
    ),
    "limitations": (
        "What limitations, constraints, weaknesses, cautions, or future work are mentioned?"
    ),
    "conclusion": (
        "What final conclusion, takeaway, or closing argument does this paper provide?"
    ),
}


FIELD_SECTION_PREFERENCES = {
    "abstract_summary": {
        "abstract": 1.0,
        "introduction": 0.8,
        "conclusion": 0.3,
    },
    "research_question_or_purpose": {
        "abstract": 1.0,
        "introduction": 1.0,
        "related_work": 0.5,
        "conclusion": 0.3,
    },
    "methods": {
        "methods": 1.0,
        "data": 0.8,
        "introduction": 0.2,
    },
    "data": {
        "data": 1.0,
        "methods": 0.9,
        "results": 0.4,
        "introduction": 0.2,
    },
    "results_or_findings": {
        "results": 1.0,
        "discussion": 0.8,
        "conclusion": 0.7,
        "abstract": 0.5,
    },
    "discussion_or_implications": {
        "discussion": 1.0,
        "conclusion": 0.8,
        "results": 0.5,
        "abstract": 0.3,
    },
    "limitations": {
        "limitations": 1.0,
        "discussion": 0.5,
        "conclusion": 0.5,
    },
    "conclusion": {
        "conclusion": 1.0,
        "discussion": 0.7,
        "abstract": 0.4,
    },
}


OUTPUT_COLUMNS = [
    "paper_name",
    "title",
    "abstract_summary",
    "research_question_or_purpose",
    "methods",
    "data",
    "results_or_findings",
    "discussion_or_implications",
    "limitations",
    "conclusion",
]