# RAG Interview Project: Multi-Source Q&A System

## Overview

This project implements a modular, multi-source Retrieval-Augmented Generation (RAG) system designed for technical interviews. It demonstrates modern Python packaging using `pyproject.toml`, a clean `src/` layout, and best practices for building a scalable and extensible knowledge retrieval pipeline.

The system supports ingestion from both local documents and web sources, stores embeddings in a persistent vector database, and provides an interactive question-answering interface.

---

## Key Features

- Multi-source ingestion from local PDF files and web URLs
- Persistent vector storage with duplicate source detection
- Modular and decoupled architecture
- Command-line driven ingestion and Q&A execution
- Container-friendly and reproducible setup

---

## Requirements

- Python 3.9 or higher
- pip and venv (recommended)
- Internet access for initial model downloads from Hugging Face

---

## Installation

Clone the repository and install the project along with optional dependencies.

```bash
git clone https://github.com/your-username/rag-interview-project.git
cd rag-interview-project

python3 -m venv .venv
source .venv/bin/activate

pip install .[dev,web]
```

## Usage
The application uses `src/main.py` as its primary entry point.
Behavior is controlled using the --ingest flag.

## Ingesting Data
Ingestion builds or updates the persistent ChromaDB vector store located in ./chroma_db.

| Mode             | 	Command                      | 	Description                                                                 |
|------------------|-------------------------------|------------------------------------------------------------------------------|
| Default scan     | 	python src/main.py --ingest	 | Scans all PDFs in ./data/ and all predefined web URLs                        |
| Selective ingest | 	python src/main.py --ingest  |  data/new.pdf https://example.com	Processes only the specified files or URLs |

### Running the Q&A System
Once the vector store exists, run the interactive Q&A loop:

```bash
Copy code
python src/main.py
```

### Example interaction:
```bash
--- RAG Q&A System Initialized ---
Vector store loaded successfully.

Ask a question about your documents (or type 'quit' to exit):
> What is Retrieval Augmented Generation?

[Thinking...]

Retrieval-Augmented Generation (RAG) is an architecture that enhances a language model
by retrieving relevant external documents before generating a response.
```

## Project Structure
The project follows the modern src/ layout convention.
rag-interview-project/
├── .gitignore
├── pyproject.toml
├── README.md
├── data/
├── chroma_db/
│
└── src/
    ├── __init__.py
    ├── main.py
    ├── ingest_data.py
    └── rag_app.py

## Architecture Overview
`main.py`
Handles CLI argument parsing and mode selection

`ingest_data.py`
Loads documents, filters duplicates, splits text, generates embeddings, and persists vectors

`rag_app.py`
Implements retrieval logic, prompt construction, and the interactive Q&A loop

## Technology Stack
|Component|	Library / Tool|	Notes|
|----------|----------|----------|
|Orchestration|	LangChain (core, community, huggingface)|	RAG chain composition and execution|
|Vector store|	ChromaDB|	Disk-backed persistent vector storage|
|Embeddings|	HuggingFaceEmbeddings|	BAAI/bge-small-en-v1.5|
|LLM|	LangChain OpenAI|	Used for answer generation|
|Document loading|	PyPDFLoader, WebBaseLoader|	PDF and web content parsing|
|Packaging|	setuptools|	Dependency management via pyproject.toml|