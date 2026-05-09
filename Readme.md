# RAG-Based Research Paper Summarization and Comparison System

This project was developed as the final project for **CSC 7644: Applied LLM Development**.

The application is a Retrieval-Augmented Generation (RAG) system for academic research papers. It allows users to upload PDF research papers, extract text, detect academic sections, retrieve relevant evidence, generate structured summaries, compare papers, and evaluate RAG summaries against baseline summaries.

The project addresses the challenge of efficiently reviewing academic papers. Instead of manually reading long research papers, users can quickly inspect extracted sections, retrieved evidence, and generated summaries.

---

# Features

- Upload and process PDF research papers
- Extract text page-by-page from PDFs
- Detect academic sections automatically
- Create overlapping text chunks with section labels
- Hybrid retrieval using:
  - Dense embeddings
  - BM25 keyword retrieval
  - Section-aware boosting
- Generate structured RAG summaries
- Generate baseline no-RAG summaries
- Compare two papers section-by-section
- Generate narrative paper comparisons
- Evaluate RAG vs baseline summaries
- Retrieval debugging and transparency tools
- Export evaluation results to CSV files

---

# Tech Stack and Architecture

## Technologies Used

- Python
- Streamlit
- OpenAI API
- PyMuPDF
- FAISS
- rank-bm25
- pandas
- NumPy

## LLM and Embedding Models

- `text-embedding-3-small`
- `gpt-5.2`

## High-Level Architecture

The system consists of the following major components:

### 1. PDF Processing
- Extracts text from uploaded PDF files using PyMuPDF.
- Cleans and prepares text for downstream processing.

### 2. Section Detection and Chunking
- Detects common academic section headings.
- Creates overlapping chunks with section labels.

### 3. Hybrid Retrieval
- Uses dense embedding retrieval with FAISS.
- Uses BM25 keyword retrieval.
- Applies section-based boosting to improve retrieval quality.

### 4. Summarization
- Generates structured RAG summaries using retrieved evidence.
- Generates baseline summaries without retrieval.

### 5. Comparison
- Compares papers section-by-section.
- Generates narrative academic comparisons.

### 6. Evaluation
- Evaluates summaries using:
  - accuracy
  - completeness
  - groundedness
  - clarity
  - schema fit

---

# Setup Instructions

## Prerequisites

Recommended environment:

- Python 3.10 or later
- pip
- OpenAI API key

---

## 1. Clone the Repository

```bash
git clone <your_repository_url>
cd <repository_name>

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS/Linux

```bash
python -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Example:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Do not commit the `.env` file to GitHub.

---

# Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.