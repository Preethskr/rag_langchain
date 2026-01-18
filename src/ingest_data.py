# src/ingest_data.py
import os
import time
import logging
from pathlib import Path
import hashlib
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- CONSTANTS ---
CHROMA_PERSIST_DIR = "chroma_db"
DATA_DIR = "data"
WEB_URLS = [
    "https://docs.langchain.com/docs/latest/concepts/",
]
MODEL_SOURCE = "HUGGINGFACE"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Error handling configuration
MAX_RETRIES = 3
RETRY_DELAY_BASE = 2  # Exponential backoff base (seconds)
REQUEST_TIMEOUT = 30  # Seconds
MAX_FILE_SIZE_MB = 100  # Skip files larger than this
MIN_CHUNK_LENGTH = 10  # Minimum characters for a valid chunk

os.environ['USER_AGENT'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'


# --- CUSTOM EXCEPTIONS ---
class IngestionError(Exception):
    """Base exception for ingestion errors."""
    pass


class FileAccessError(IngestionError):
    """Error accessing or reading a file."""
    pass


class PDFParsingError(IngestionError):
    """Error parsing PDF content."""
    pass


class WebLoadError(IngestionError):
    """Error loading content from web URL."""
    pass


class EmbeddingError(IngestionError):
    """Error generating embeddings."""
    pass


class VectorStoreError(IngestionError):
    """Error with vector store operations."""
    pass


# --- STATUS TRACKING ---
class SourceStatus(Enum):
    SUCCESS = "success"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    SKIPPED_EMPTY = "skipped_empty"
    SKIPPED_TOO_LARGE = "skipped_too_large"
    SKIPPED_UNSUPPORTED = "skipped_unsupported"
    FAILED_ACCESS = "failed_access"
    FAILED_PARSING = "failed_parsing"
    FAILED_NETWORK = "failed_network"
    FAILED_UNKNOWN = "failed_unknown"


@dataclass
class SourceResult:
    """Tracks the result of processing a single source."""
    source: str
    status: SourceStatus
    chunks_created: int = 0
    error_message: Optional[str] = None


@dataclass
class IngestionReport:
    """Summary report of the entire ingestion process."""
    results: List[SourceResult] = field(default_factory=list)
    total_sources: int = 0
    successful: int = 0
    skipped: int = 0
    failed: int = 0
    total_chunks: int = 0

    def add_result(self, result: SourceResult):
        self.results.append(result)
        self.total_sources += 1
        if result.status == SourceStatus.SUCCESS:
            self.successful += 1
            self.total_chunks += result.chunks_created
        elif result.status.name.startswith("SKIPPED"):
            self.skipped += 1
        else:
            self.failed += 1

    def print_summary(self):
        print("\n" + "=" * 60)
        print("INGESTION REPORT")
        print("=" * 60)
        print(f"Total sources processed: {self.total_sources}")
        print(f"  Successful: {self.successful}")
        print(f"  Skipped:    {self.skipped}")
        print(f"  Failed:     {self.failed}")
        print(f"Total chunks created: {self.total_chunks}")

        if self.failed > 0:
            print("\n--- Failed Sources ---")
            for r in self.results:
                if r.status.name.startswith("FAILED"):
                    print(f"  {r.source}")
                    print(f"    Status: {r.status.value}")
                    print(f"    Error: {r.error_message}")
        print("=" * 60)

def retry_with_backoff(func, max_retries: int = MAX_RETRIES, *args, **kwargs):
    """Execute a function with exponential backoff retry logic."""
    last_exception = None
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            if attempt < max_retries - 1:
                delay = RETRY_DELAY_BASE ** attempt
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                time.sleep(delay)
    raise last_exception


def validate_file(file_path: Path) -> tuple[bool, Optional[str]]:
    """
    Validates a file before processing.
    Returns: (is_valid, error_message)
    """
    # Check if file exists
    if not file_path.exists():
        return False, f"File not found: {file_path}"

    # Check file permissions
    if not os.access(file_path, os.R_OK):
        return False, f"Permission denied: {file_path}"

    # Check file size
    file_size_mb = file_path.stat().st_size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({file_size_mb:.1f}MB > {MAX_FILE_SIZE_MB}MB limit)"

    # Check if file is empty
    if file_path.stat().st_size == 0:
        return False, "File is empty"

    return True, None


def validate_documents(docs: List[Document], source: str) -> List[Document]:
    """
    Validates loaded documents, filtering out empty or invalid ones.
    """
    valid_docs = []
    for i, doc in enumerate(docs):
        content = doc.page_content.strip() if doc.page_content else ""

        if not content:
            logger.warning(f"Empty document (page {i}) from {source}")
            continue

        if len(content) < MIN_CHUNK_LENGTH:
            logger.warning(f"Document too short (page {i}, {len(content)} chars) from {source}")
            continue

        valid_docs.append(doc)

    return valid_docs


def validate_chunks(chunks: List[Document]) -> List[Document]:
    """Filters out empty or too-short chunks."""
    valid_chunks = []
    for chunk in chunks:
        content = chunk.page_content.strip() if chunk.page_content else ""
        if content and len(content) >= MIN_CHUNK_LENGTH:
            valid_chunks.append(chunk)
    return valid_chunks


def load_pdf_with_error_handling(file_path: str) -> tuple[List[Document], Optional[str]]:
    """
    Loads a PDF with specific error handling for common PDF issues.
    Returns: (documents, error_message)
    """
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        # Check for scanned/image-only PDFs (no extractable text)
        total_text = "".join(doc.page_content for doc in docs)
        if not total_text.strip():
            return [], "PDF contains no extractable text (possibly scanned/image-only)"

        return docs, None

    except Exception as e:
        error_str = str(e).lower()

        # Detect specific PDF errors
        if "password" in error_str or "encrypted" in error_str:
            return [], "PDF is password-protected or encrypted"
        elif "pdf" in error_str and ("invalid" in error_str or "corrupt" in error_str):
            return [], "PDF file is corrupted or invalid"
        elif "memory" in error_str:
            return [], "PDF too large to process (memory error)"
        else:
            return [], f"PDF parsing error: {e}"


def load_url_with_error_handling(url: str) -> tuple[List[Document], Optional[str]]:
    """
    Loads a URL with specific error handling for common web issues.
    Returns: (documents, error_message)
    """
    import requests
    from requests.exceptions import (
        ConnectionError, Timeout, HTTPError, SSLError, TooManyRedirects
    )

    try:
        # First, check if URL is accessible
        response = requests.head(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        response.raise_for_status()

        # Now load with LangChain
        def do_load():
            loader = WebBaseLoader(url)
            return loader.load()

        docs = retry_with_backoff(do_load, max_retries=MAX_RETRIES)

        # Check for empty content
        total_text = "".join(doc.page_content for doc in docs)
        if not total_text.strip():
            return [], "URL returned empty content"

        return docs, None

    except Timeout:
        return [], f"Request timed out after {REQUEST_TIMEOUT}s"
    except SSLError as e:
        return [], f"SSL certificate error: {e}"
    except ConnectionError:
        return [], "Failed to connect (network error or URL unreachable)"
    except TooManyRedirects:
        return [], "Too many redirects"
    except HTTPError as e:
        return [], f"HTTP error: {e.response.status_code}"
    except Exception as e:
        return [], f"Web loading error: {e}"


def load_documents_from_source(source_identifier: str) -> tuple[List[Document], SourceStatus, Optional[str]]:
    """
    Loads documents from a single source (URL or file) with comprehensive error handling.

    Returns:
        tuple: (documents, status, error_message)
    """
    source_id = hashlib.sha256(source_identifier.encode('utf-8')).hexdigest()
    docs = []
    status = SourceStatus.SUCCESS
    error_msg = None

    try:
        if source_identifier.lower().startswith(("http://", "https://")):
            # Case 1: Web URL
            logger.info(f"Loading from URL: {source_identifier}")
            docs, error_msg = load_url_with_error_handling(source_identifier)

            if error_msg:
                return [], SourceStatus.FAILED_NETWORK, error_msg

        elif Path(source_identifier).is_file():
            # Case 2: Local File
            file_path = Path(source_identifier)
            file_extension = file_path.suffix.lower()

            # Validate file first
            is_valid, validation_error = validate_file(file_path)
            if not is_valid:
                if "too large" in validation_error:
                    return [], SourceStatus.SKIPPED_TOO_LARGE, validation_error
                return [], SourceStatus.FAILED_ACCESS, validation_error

            if file_extension == ".pdf":
                logger.info(f"Loading PDF: {source_identifier}")
                docs, error_msg = load_pdf_with_error_handling(source_identifier)

                if error_msg:
                    return [], SourceStatus.FAILED_PARSING, error_msg
            else:
                return [], SourceStatus.SKIPPED_UNSUPPORTED, f"Unsupported file type: {file_extension}"

        else:
            return [], SourceStatus.FAILED_ACCESS, f"Source not found: {source_identifier}"

        # Validate loaded documents
        docs = validate_documents(docs, source_identifier)

        if not docs:
            return [], SourceStatus.SKIPPED_EMPTY, "No valid content extracted"

        # Add metadata
        for doc in docs:
            doc.metadata["source_id"] = source_id
            doc.metadata["source_path"] = source_identifier

        return docs, SourceStatus.SUCCESS, None

    except PermissionError:
        return [], SourceStatus.FAILED_ACCESS, "Permission denied"
    except MemoryError:
        return [], SourceStatus.FAILED_PARSING, "Out of memory - file too large"
    except Exception as e:
        logger.exception(f"Unexpected error loading {source_identifier}")
        return [], SourceStatus.FAILED_UNKNOWN, str(e)


def initialize_embedding_model():
    """Initialize the embedding model with error handling."""
    logger.info(f"Initializing Embedding Model using: {MODEL_SOURCE}...")

    try:
        if MODEL_SOURCE == "HUGGINGFACE":
            embedding_model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en-v1.5",
                encode_kwargs={'normalize_embeddings': True}
            )
        elif MODEL_SOURCE == "OPENAI":
            if not os.environ.get("OPENAI_API_KEY"):
                raise EmbeddingError("OPENAI_API_KEY environment variable not set")
            from langchain_openai import OpenAIEmbeddings
            embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        else:
            raise EmbeddingError(f"Invalid MODEL_SOURCE: {MODEL_SOURCE}")

        return embedding_model

    except Exception as e:
        if "OPENAI_API_KEY" in str(e):
            raise EmbeddingError("Invalid or missing OpenAI API key") from e
        elif "connection" in str(e).lower():
            raise EmbeddingError("Failed to download embedding model (network error)") from e
        else:
            raise EmbeddingError(f"Failed to initialize embedding model: {e}") from e


def initialize_vector_store(embedding_model) -> tuple[Optional[Chroma], Optional[any]]:
    """Initialize or load the vector store with error handling."""
    try:
        if os.path.exists(CHROMA_PERSIST_DIR):
            vectorstore = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embedding_model
            )
            collection = vectorstore._collection
            logger.info(f"Vector store loaded. Current size: {collection.count()} chunks.")
            return vectorstore, collection
        else:
            logger.info("Vector store not found. Will create new index.")
            return None, None

    except Exception as e:
        if "dimension" in str(e).lower():
            raise VectorStoreError(
                "Embedding dimension mismatch. Delete chroma_db/ and re-ingest."
            ) from e
        else:
            raise VectorStoreError(f"Failed to load vector store: {e}") from e


def persist_vector_store(vectorstore: Chroma) -> None:
    """Persist vector store with error handling."""
    try:
        vectorstore.persist()
    except PermissionError:
        raise VectorStoreError("Permission denied writing to chroma_db/")
    except OSError as e:
        if "space" in str(e).lower() or "disk" in str(e).lower():
            raise VectorStoreError("Disk full - cannot persist vector store")
        raise VectorStoreError(f"Failed to persist vector store: {e}")


def add_documents_to_vectorstore(
    vectorstore: Optional[Chroma],
    chunks: List[Document],
    embedding_model,
    batch_size: int = 100
) -> Chroma:
    """
    Add documents to vector store with batching and error handling.
    Batching prevents memory issues with large document sets.
    """
    try:
        if vectorstore:
            # Append in batches
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                logger.info(f"Adding batch {i // batch_size + 1} ({len(batch)} chunks)...")
                vectorstore.add_documents(batch)
            return vectorstore
        else:
            # Create new - process in one go for initial creation
            logger.info(f"Creating new vector store with {len(chunks)} chunks...")
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory=CHROMA_PERSIST_DIR
            )
            return vectorstore

    except Exception as e:
        error_str = str(e).lower()
        if "rate limit" in error_str:
            raise EmbeddingError("Rate limited by embedding API. Try again later.")
        elif "token" in error_str and "limit" in error_str:
            raise EmbeddingError("Document too long for embedding model")
        elif "memory" in error_str:
            raise EmbeddingError("Out of memory during embedding. Reduce batch size.")
        else:
            raise EmbeddingError(f"Failed to embed documents: {e}")


def ingest_documents() -> IngestionReport:
    """
    Main ingestion function with comprehensive error handling.

    Returns:
        IngestionReport: Summary of the ingestion process
    """
    print("=" * 60)
    print("DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    report = IngestionReport()

    # 1. Initialize embedding model
    try:
        embedding_model = initialize_embedding_model()
    except EmbeddingError as e:
        logger.error(f"Failed to initialize embedding model: {e}")
        print(f"\nFATAL ERROR: {e}")
        print("Ingestion aborted.")
        return report

    # 2. Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    # 3. Load or initialize vector store
    try:
        vectorstore, collection = initialize_vector_store(embedding_model)
    except VectorStoreError as e:
        logger.error(f"Vector store error: {e}")
        print(f"\nFATAL ERROR: {e}")
        print("Ingestion aborted.")
        return report

    # 4. Gather sources to process
    sources_to_process = []

    # Local files
    if Path(DATA_DIR).is_dir():
        logger.info(f"Scanning '{DATA_DIR}' for files...")
        for file_path in Path(DATA_DIR).iterdir():
            if file_path.is_file():
                sources_to_process.append(str(file_path))
    else:
        logger.warning(f"Data directory '{DATA_DIR}' not found")

    # Web URLs
    if WEB_URLS:
        logger.info(f"Found {len(WEB_URLS)} configured URLs")
        sources_to_process.extend(WEB_URLS)

    if not sources_to_process:
        logger.warning("No sources to process")
        print("\nNo files in 'data/' or configured URLs. Nothing to ingest.")
        return report

    print(f"\nProcessing {len(sources_to_process)} sources...\n")

    # 5. Process each source
    all_chunks = []

    for source in sources_to_process:
        source_id = hashlib.sha256(source.encode('utf-8')).hexdigest()

        # Check for duplicates
        if collection:
            try:
                results = collection.get(where={"source_id": source_id}, limit=1)
                if results and results['ids']:
                    logger.info(f"Skipping (duplicate): {source}")
                    report.add_result(SourceResult(
                        source=source,
                        status=SourceStatus.SKIPPED_DUPLICATE
                    ))
                    continue
            except Exception as e:
                logger.warning(f"Error checking duplicates for {source}: {e}")

        # Load documents
        docs, status, error_msg = load_documents_from_source(source)

        if status != SourceStatus.SUCCESS:
            report.add_result(SourceResult(
                source=source,
                status=status,
                error_message=error_msg
            ))
            continue

        # Split into chunks
        chunks = text_splitter.split_documents(docs)
        chunks = validate_chunks(chunks)

        if not chunks:
            report.add_result(SourceResult(
                source=source,
                status=SourceStatus.SKIPPED_EMPTY,
                error_message="No valid chunks after splitting"
            ))
            continue

        all_chunks.extend(chunks)
        report.add_result(SourceResult(
            source=source,
            status=SourceStatus.SUCCESS,
            chunks_created=len(chunks)
        ))
        logger.info(f"Loaded {len(chunks)} chunks from: {source}")

    # 6. Add to vector store
    if not all_chunks:
        print("\nNo new documents to ingest. Vector store is up-to-date.")
        report.print_summary()
        return report

    print(f"\nEmbedding {len(all_chunks)} chunks...")

    try:
        vectorstore = add_documents_to_vectorstore(
            vectorstore, all_chunks, embedding_model
        )
    except EmbeddingError as e:
        logger.error(f"Embedding failed: {e}")
        print(f"\nERROR during embedding: {e}")
        report.print_summary()
        return report

    # 7. Persist
    try:
        persist_vector_store(vectorstore)
        logger.info(f"Vector store saved. Total chunks: {vectorstore._collection.count()}")
    except VectorStoreError as e:
        logger.error(f"Failed to persist: {e}")
        print(f"\nWARNING: Failed to save vector store: {e}")
        print("Data may be lost on restart!")

    report.print_summary()
    return report



if __name__ == "__main__":
    ingest_documents()