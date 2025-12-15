# src/ingest_data.py
import os
from pathlib import Path
import hashlib
from typing import List # Add List for type hinting

# LangChain Imports (ensure all of these are present)
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

# --- CONSTANTS ---
CHROMA_PERSIST_DIR = "chroma_db"
DATA_DIR = "data" # Directory to search for local files
# Define a list of URLs to always check (you can populate this from a config file later)
WEB_URLS = [
    "https://docs.langchain.com/docs/latest/concepts/",
    # Add more URLs here as needed
]
MODEL_SOURCE = "HUGGINGFACE"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Set the USER_AGENT environment variable - We use a standard browser User-Agent string to mimic a real user request.
os.environ['USER_AGENT'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'

def load_documents_from_source(source_identifier: str) -> List[Document]:
    """
    Loads documents from a single source (URL or file) and adds a unique source ID.
    Handles loading errors and returns an empty list on failure.
    """
    # Unique identifier for each document
    source_id = hashlib.sha256(source_identifier.encode('utf-8')).hexdigest()
    docs = []

    try:
        if source_identifier.lower().startswith(("http://", "https://")):
            # Case 1: Web URL
            print(f"   -> Loading from URL: {source_identifier}")
            loader = WebBaseLoader(source_identifier)
            docs = loader.load()

        elif Path(source_identifier).is_file():
            # Case 2: Local File (supports PDF)
            file_extension = Path(source_identifier).suffix
            if file_extension.lower() == ".pdf":
                print(f"   -> Loading from PDF file: {source_identifier}")
                loader = PyPDFLoader(source_identifier)
                docs = loader.load()
            else:
                print(f"   -> WARNING: Unsupported file type: {file_extension}. Skipping.")
                return []

        else:
            # Case 3: Source is neither a URL nor an existing file
            print(f"   -> WARNING: Source not found (Skipping): {source_identifier}")
            return []

        # Assign the unique ID and source path to all loaded documents
        for doc in docs:
            doc.metadata["source_id"] = source_id
            doc.metadata["source_path"] = source_identifier

        return docs

    except Exception as e:
        print(f"   -> ERROR: Failed to load source {source_identifier}. Reason: {e}")
        return []


def ingest_documents():
    print("--- Starting Document Ingestion ---")

    # 1. API Key Check (Only needed for OpenAI)
    if MODEL_SOURCE == "OPENAI":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set. Please set it.")


    # 2. Initialize the Text Splitter (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    print(f"3. Initializing Embedding Model using: {MODEL_SOURCE}...")
    if MODEL_SOURCE == "HUGGINGFACE":
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            encode_kwargs={'normalize_embeddings': True}
        )

    elif MODEL_SOURCE == "OPENAI":
        from langchain_openai import OpenAIEmbeddings
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    else:
        raise ValueError(f"Invalid MODEL_SOURCE: {MODEL_SOURCE}")

    # 3. Load or Initialize the Vector Store
    if os.path.exists(CHROMA_PERSIST_DIR):
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding_model
        )
        collection = vectorstore._collection
        print(f"2. Vector store found. Current index size: {collection.count()} chunks.")
    else:
        vectorstore = None
        collection = None
        print("2. Vector store NOT found. A new index will be created.")

    # 4. Aggregate all sources (Folder and URLs) in the list
    sources_to_process = []

    # A. Local files in data/
    if Path(DATA_DIR).is_dir():
        print(f"3. Searching for files in '{DATA_DIR}' folder...")
        for file_path in Path(DATA_DIR).iterdir():
            if file_path.is_file() and file_path.suffix.lower() == ".pdf":
                sources_to_process.append(str(file_path))

    # B. Explicit Web URLs
    if WEB_URLS:
        print(f"   -> Found {len(WEB_URLS)} explicit URLs to check.")
        sources_to_process.extend(WEB_URLS)

    # 5. Loop, Filter, and Load Documents
    all_documents = []

    if not sources_to_process:
        print("4. No files found in 'data/' or configured URLs. Exiting.")
        return

    print(f"4. Processing {len(sources_to_process)} unique sources...")

    for source in sources_to_process:
        source_id = hashlib.sha256(source.encode('utf-8')).hexdigest()

        # Check for duplicates using the source_id
        if collection:
            results = collection.get(where={"source_id": source_id}, limit=1)
            if results and results['ids']:
                print(f"   -> Skipping source: {source} (Reason: Data already ingested.)")
                continue

        # If not skipped, attempt to load
        docs_to_ingest = load_documents_from_source(source)
        all_documents.extend(docs_to_ingest)

    if not all_documents:
        print("5. No new documents were loaded for ingestion. Vector store is up-to-date.")
        return

    print(f"5. Splitting {len(all_documents)} new documents into chunks...")
    chunks = text_splitter.split_documents(all_documents)
    print(f"   -> Created {len(chunks)} new chunks for embedding.")

    # 6. Create OR Append to the Vector Store (Unchanged logic)
    if vectorstore:
        # Case A: Vector store EXISTS -> Append new chunks
        print(f"5. Vector store found. Appending {len(chunks)} new chunks...")
        vectorstore.add_documents(chunks)

    else:
        # Case B: Vector store DOES NOT EXIST -> Create new index
        print("5. Vector store NOT found. Creating new vector store...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR
        )

    vectorstore.persist()
    print(f"6. Ingestion Complete! Total documents indexed: {vectorstore._collection.count()}")



if __name__ == "__main__":
    ingest_documents()