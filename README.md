RAG Interview Project: Multi-Source Q&A SystemModular Retrieval-Augmented Generation (RAG) with LangChain and ChromaDBThis project implements a fully containerized, multi-source RAG system designed for technical interviews. It demonstrates modern Python packaging (pyproject.toml), modular code structure, and best practices for building an efficient, extensible knowledge retrieval pipeline.Core Features:Multi-Source Ingestion: Ingests knowledge from local PDF files (data/ folder) and live web URLs.Intelligent Indexing: Automatically tracks sources using unique IDs, skipping files or URLs that have already been vectorized to prevent duplicates and save compute time.Decoupled Architecture: Separates ingestion, retrieval, and generation logic into dedicated modules (ingest_data.py, rag_app.py).Command Line Control: Allows users to easily switch between Q&A mode, default scanning, and selective source ingestion.🚀 Quick Start1. RequirementsPython 3.9+pip and venv (recommended)Access to the Hugging Face model hub (Internet connection required for initial model download).2. Setup and InstallationClone the repository and install the project along with its optional dependencies (web for scraping and dev for testing tools).Bash# Clone the repository
git clone https://github.com/your-username/rag-interview-project.git
cd rag-interview-project

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the project and all dependencies (including 'web' for scraping)
pip install .[dev,web]

UsageThe application uses the src/main.py script as its primary entry point, controlled by the --ingest flag.1. Ingesting Data (Building the Vector Store)Ingestion creates or updates the persistent ChromaDB index in the ./chroma_db folder.GoalCommandDescriptionDefault Scanpython src/main.py --ingestScans all PDF files in ./data/ and all hardcoded WEB_URLS in src/ingest_data.py.Selective Ingestpython src/main.py --ingest data/new.pdf https://new.blog.comOnly processes the explicitly listed file(s) and URL(s).2. Running the Q&A SystemOnce the vector store has been built (i.e., ./chroma_db exists), you can run the interactive Q&A console.Bash# Runs the interactive Q&A loop if the vector store exists
python src/main.py
Example Session:--- RAG Q&A System Initialized ---
Vector store loaded successfully.
Ask a question about your documents (or type 'quit' to exit): 
> What is Retrieval Augmented Generation?

[Thinking...]

The retrieved context explains that Retrieval-Augmented Generation (RAG) is an architecture that augments a Large Language Model (LLM) with external knowledge...

Ask a question about your documents (or type 'quit' to exit): 
> quit
⚙️ Project StructureThe project follows the modern src-layout convention:rag-interview-project/
├── .gitignore          # Ignores build artifacts and the chroma_db
├── pyproject.toml      # Project metadata and dependencies (PEP 621)
├── README.md           # You are here!
├── data/               # Input folder for source PDF files
├── chroma_db/          # Persistence directory for the vector store (IGNORED by Git)
│
└── src/                # Source code package
    ├── __init__.py
    ├── main.py         # Entry point (handles argument parsing and mode selection)
    ├── ingest_data.py  # Handles document loading, filtering, splitting, embedding, and vector storage
    └── rag_app.py      # Core logic for retrieval, LLM prompting, and the Q&A loop

# Technologies and Stack
Component,Library/Tool,Notes
Orchestration,"LangChain (Core, Community, HuggingFace)",Provides the framework for RAG chain management.
Vector Store,ChromaDB,"Used in persistent, disk-backed mode for fast local vector retrieval."
Embedding Model,HuggingFaceEmbeddings,Uses the highly optimized BAAI/bge-small-en-v1.5 for document embedding.
LLM (Generator),LangChain-OpenAI,Configured to use a standard LLM endpoint for final answer generation.
Data Ingestion,"PyPDFLoader, WebBaseLoader",Handles parsing of PDF documents and live web pages (requires beautifulsoup4).
Packaging,setuptools,Modern dependency and build management via pyproject.toml.