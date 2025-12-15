import os
import shutil
# Loaders and Components from community packages
from langchain_community.document_loaders import TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings  # For Hugging Face
# You may need to run 'pip install pypdf' for PDF loading
from langchain_community.document_loaders import PyPDFLoader

# --- MODEL CONFIGURATION ---
# Change to "OPENAI" for proprietary models (requires API key)
MODEL_SOURCE = "HUGGINGFACE"
# ---------------------------

# --- Configuration Constants ---
DATA_PATH = "./data/"
PDF_FILE = os.path.join(DATA_PATH, "corporate_handbook.pdf")
CHROMA_PERSIST_DIR = "./chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Placeholder for Web URLs (Ready for the next step)
WEB_URLS = [
    # "https://www.example.com/page1",
]


def create_dummy_pdf_file():
    """Helper to create a temporary text file for testing if no PDF is available."""
    os.makedirs(DATA_PATH, exist_ok=True)
    if not os.path.exists(PDF_FILE):
        with open(PDF_FILE, 'w') as f:
            f.write(
                "The company's PTO policy grants 20 days off per year for full-time employees. Unused days do not roll over. All requests must be submitted through the internal HR portal at least two weeks in advance. The employee handbook is the source of truth for all HR questions.")
        print(f"Created dummy file: {PDF_FILE}")


def ingest_documents():
    print("--- Starting Document Ingestion ---")

    # 1. API Key Check (Only needed for OpenAI)
    if MODEL_SOURCE == "OPENAI":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set. Please set it.")

    # Optional: Create dummy file if needed (Ensure you use TextLoader if you use this)
    # create_dummy_pdf_file()

    # 2. Initialize the Text Splitter (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    # 3. Load Documents from Multiple Sources
    all_documents = []

    # --- Load PDF/Text File ---
    print(f"1a. Loading PDF from: {PDF_FILE}")
    # Use PyPDFLoader for real PDFs, or TextLoader for the dummy file
    if os.path.exists(PDF_FILE):
        if "PDF" in open(PDF_FILE, 'rb').read(4).decode('latin-1', errors='ignore'):
            loader = PyPDFLoader(PDF_FILE)
        else:
            loader = TextLoader(PDF_FILE)  # Use this if it's a plain text dummy file

        all_documents.extend(loader.load())

    # --- Load URLs (Will be activated next) ---
    if WEB_URLS:
        print(f"1b. Loading {len(WEB_URLS)} web pages...")
        web_loader = WebBaseLoader(WEB_URLS)
        all_documents.extend(web_loader.load())

    print(f"2. Splitting all documents ({len(all_documents)} initial docs)...")
    chunks = text_splitter.split_documents(all_documents)
    print(f"   -> Created a total of {len(chunks)} chunks.")

    # 4. Define the Embedding Model
    print(f"3. Initializing Embedding Model using: {MODEL_SOURCE}...")

    if MODEL_SOURCE == "HUGGINGFACE":
        embedding_model = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            encode_kwargs={'normalize_embeddings': True}
        )

    elif MODEL_SOURCE == "OPENAI":
        from langchain_openai import OpenAIEmbeddings
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    else:
        raise ValueError(f"Invalid MODEL_SOURCE: {MODEL_SOURCE}")

    # 5. Create and Persist the Vector Store
    if os.path.exists(CHROMA_PERSIST_DIR):
        print(f"4. Deleting existing vector store at {CHROMA_PERSIST_DIR}...")
        shutil.rmtree(CHROMA_PERSIST_DIR)

    print("5. Creating new vector store and saving to disk...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR
    )

    print(f"6. Ingestion Complete! Vector store saved to {CHROMA_PERSIST_DIR}")


if __name__ == "__main__":
    ingest_documents()