import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Generator, Iterator, Literal
from pathlib import Path
from enum import Enum

from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.embeddings import Embeddings

# --- Configuration Constants ---
CHROMA_PERSIST_DIR = "./chroma_db"

# --- Model Provider Configuration ---
#Can be Set via environment variable: MODEL_PROVIDER=dev or MODEL_PROVIDER=prod
class ModelProvider(Enum):
    DEV = "dev"          # HuggingFace embeddings + Ollama (free, local)
    PROD = "prod"        # HuggingFace embeddings + Claude (paid, cloud)
    OPENAI = "openai"    # HuggingFace embeddings + GPT (paid, cloud)


# Get provider from environment, default to dev
MODEL_PROVIDER = ModelProvider(os.environ.get("MODEL_PROVIDER", "dev").lower())

# --- Embedding Configuration (same for all providers) ---
# Using HuggingFace embeddings ==> one vector store, free embeddings
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# --- Model Configuration per Provider ---
# Only LLM changes between environments, embeddings stay the same
MODEL_CONFIG = {
    ModelProvider.DEV: {
        "llm_model": "gemma3:4b",                      # Ollama (local)
        "llm_provider": "ollama",
        "description": "Development (Ollama - Free/Local)"
    },
    ModelProvider.PROD: {
        "llm_model": "claude-sonnet-4-20250514",              # Anthropic Claude
        "llm_provider": "anthropic",
        "description": "Production (Claude)"
    },
    ModelProvider.OPENAI: {
        "llm_model": "gpt-4o",                         # OpenAI GPT
        "llm_provider": "openai",
        "description": "OpenAI (GPT-4o)"
    },
}

# --- Hybrid Search Configuration ---
DENSE_WEIGHT = 0.5  # Weight for dense (embedding) retrieval
SPARSE_WEIGHT = 0.5  # Weight for sparse (BM25) retrieval
TOP_K = 4  # Number of documents to retrieve

# --- Source Attribution Configuration ---
SHOW_SOURCES = True  # Toggle source display
SNIPPET_LENGTH = 200  # Characters to show from each chunk


def get_embedding_model() -> Embeddings:
    """
    Returns the embedding model (HuggingFace - same for all providers).
    This ensures one vector store works across all environments.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    print(f"   Using HuggingFace embeddings: {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={'normalize_embeddings': True}
    )


def get_llm(provider: ModelProvider = MODEL_PROVIDER, streaming: bool = False) -> BaseChatModel:
    """
    Returns the appropriate LLM based on provider.
    """
    config = MODEL_CONFIG[provider]

    if config["llm_provider"] == "ollama":
        from langchain_community.chat_models import ChatOllama
        print(f"   Using Ollama LLM: {config['llm_model']}")
        return ChatOllama(
            model=config["llm_model"],
            temperature=0,
        )

    elif config["llm_provider"] == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError("ANTHROPIC_API_KEY required for Claude")
        from langchain_anthropic import ChatAnthropic
        print(f"   Using Claude LLM: {config['llm_model']}")
        return ChatAnthropic(
            model=config["llm_model"],
            temperature=0,
            streaming=streaming,
        )

    elif config["llm_provider"] == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY required for OpenAI")
        from langchain_openai import ChatOpenAI
        print(f"   Using OpenAI LLM: {config['llm_model']}")
        return ChatOpenAI(
            model=config["llm_model"],
            temperature=0,
            streaming=streaming,
        )

    else:
        raise ValueError(f"Unknown LLM provider: {config['llm_provider']}")


@dataclass
class Source:
    """Represents a source document used in the response."""
    content: str
    source_file: str
    page_number: Optional[int]
    chunk_index: int
    relevance_rank: int

    def get_snippet(self, max_length: int = SNIPPET_LENGTH) -> str:
        """Returns a truncated snippet of the content."""
        text = self.content.strip().replace("\n", " ")
        if len(text) <= max_length:
            return text
        return text[:max_length].rsplit(" ", 1)[0] + "..."

    def get_source_name(self) -> str:
        """Returns a clean source name."""
        if self.source_file.startswith(("http://", "https://")):
            # For URLs, show domain + path
            from urllib.parse import urlparse
            parsed = urlparse(self.source_file)
            return f"{parsed.netloc}{parsed.path[:30]}..."
        else:
            # For files, show just the filename
            return Path(self.source_file).name


@dataclass
class RAGResponse:
    """Contains the answer and its source attribution."""
    answer: str
    sources: List[Source]
    question: str

    def format_sources(self) -> str:
        """Formats sources for display."""
        if not self.sources:
            return "No sources found."

        lines = ["\n" + "=" * 60]
        lines.append("SOURCES")
        lines.append("=" * 60)

        # Group sources by file
        sources_by_file = {}
        for src in self.sources:
            name = src.get_source_name()
            if name not in sources_by_file:
                sources_by_file[name] = []
            sources_by_file[name].append(src)

        for file_name, file_sources in sources_by_file.items():
            lines.append(f"\n[{file_name}]")
            for src in file_sources:
                page_info = f" (Page {src.page_number})" if src.page_number else ""
                lines.append(f"  Rank #{src.relevance_rank}{page_info}:")
                lines.append(f"    \"{src.get_snippet()}\"")

        lines.append("=" * 60)
        return "\n".join(lines)

    def __str__(self) -> str:
        output = f"Answer: {self.answer}"
        if SHOW_SOURCES:
            output += self.format_sources()
        return output


def extract_source_metadata(doc: Document, rank: int) -> Source:
    """Extracts source information from a LangChain Document."""
    metadata = doc.metadata or {}

    # Try to get source file path
    source_file = (
        metadata.get("source_path") or
        metadata.get("source") or
        metadata.get("file_path") or
        "Unknown"
    )

    # Try to get page number
    page_number = metadata.get("page")
    if page_number is not None:
        try:
            page_number = int(page_number) + 1  # Convert 0-indexed to 1-indexed
        except (ValueError, TypeError):
            page_number = None

    # Get chunk index if available
    chunk_index = metadata.get("chunk_index", rank)

    return Source(
        content=doc.page_content,
        source_file=source_file,
        page_number=page_number,
        chunk_index=chunk_index,
        relevance_rank=rank
    )


class RAGApplication:
    """
    RAG Application with source attribution support.
    Supports multiple model providers (dev/prod/openai).
    """

    def __init__(self, provider: Optional[ModelProvider] = None):
        """
        Initialize RAG Application.

        Args:
            provider: ModelProvider enum (DEV, PROD, OPENAI).
                     If None, uses MODEL_PROVIDER from environment.
        """
        self.provider = provider or MODEL_PROVIDER
        config = MODEL_CONFIG[self.provider]

        print("=" * 60)
        print("Initializing RAG Application")
        print(f"Mode: {config['description']}")
        print("=" * 60)

        # 1. Initialize Embedding Model (same for all providers)
        print("1. Loading embedding model...")
        self.embedding_model = get_embedding_model()

        # 2. Load the Saved Vector Store
        print("2. Loading saved vector store...")
        if not os.path.exists(CHROMA_PERSIST_DIR):
            raise ValueError(
                f"Vector store not found at '{CHROMA_PERSIST_DIR}'. "
                "Please run 'python src/ingest_data.py' first to ingest documents."
            )

        self.vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=self.embedding_model
        )

        # 2b. Verify vector store is not empty
        doc_count = self.vectorstore._collection.count()
        print(f"   Found {doc_count} documents in vector store")

        if doc_count == 0:
            raise ValueError(
                "Vector store is empty! This can happen if:\n"
                "  1. You haven't ingested documents yet - run 'python src/ingest_data.py'\n"
                "  2. Embeddings mismatch - delete './chroma_db' and re-ingest\n"
                "     (The app uses HuggingFace embeddings: BAAI/bge-small-en-v1.5)"
            )

        # 3. Create Hybrid Retriever
        print("3. Creating hybrid retriever (BM25 + Dense)...")
        self.retriever = self._create_hybrid_retriever()

        # 4. Initialize LLM
        print("4. Initializing LLM...")
        self.llm = get_llm(self.provider, streaming=False)

        # 5. Define prompt template
        self.prompt_template = ChatPromptTemplate.from_template(
            """You are an expert Q&A assistant for a corporate handbook.
Answer the user's question based ONLY on the following context.
If the answer is not found in the context, clearly state that you do not have the information.

Context:
{context}

Question: {question}

Answer:"""
        )

        print("=" * 60)
        print("RAG Application Ready!")
        print("=" * 60)

    def _create_hybrid_retriever(self) -> EnsembleRetriever:
        """Creates the hybrid BM25 + Dense retriever."""
        # Dense retriever
        dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": TOP_K})

        # Sparse retriever (BM25)
        all_docs = self.vectorstore.get()
        documents = []
        for i, content in enumerate(all_docs["documents"]):
            metadata = all_docs["metadatas"][i] if all_docs["metadatas"] else {}
            documents.append(Document(page_content=content, metadata=metadata))

        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = TOP_K

        # Ensemble retriever
        return EnsembleRetriever(
            retrievers=[bm25_retriever, dense_retriever],
            weights=[SPARSE_WEIGHT, DENSE_WEIGHT]
        )

    def retrieve(self, question: str) -> List[Document]:
        """Retrieves relevant documents for a question."""
        return self.retriever.invoke(question)

    def generate(self, question: str, context: str) -> str:
        """Generates an answer given question and context."""
        prompt = self.prompt_template.format(context=context, question=question)
        response = self.llm.invoke(prompt)
        return response.content

    def query(self, question: str) -> RAGResponse:
        """
        Main query method with source attribution.

        Returns:
            RAGResponse containing answer and source documents
        """
        # Step 1: Retrieve relevant documents
        retrieved_docs = self.retrieve(question)

        # Step 2: Extract source metadata
        sources = [
            extract_source_metadata(doc, rank=i + 1)
            for i, doc in enumerate(retrieved_docs)
        ]

        # Step 3: Format context for LLM
        context = "\n\n---\n\n".join(
            f"[Source {i + 1}]: {doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        )

        # Step 4: Generate answer
        answer = self.generate(question, context)

        return RAGResponse(
            answer=answer,
            sources=sources,
            question=question
        )

    def stream_query(self, question: str) -> Generator[dict, None, None]:
        """
        Streaming query method - yields tokens as they're generated.

        Yields:
            dict with keys:
                - 'type': 'retrieval' | 'token' | 'sources' | 'done'
                - 'content': the data for that event

        Example:
            for event in app.stream_query("What is PTO?"):
                if event['type'] == 'token':
                    print(event['content'], end='', flush=True)
        """
        # Step 1: Retrieve (yield status)
        yield {'type': 'status', 'content': 'Retrieving relevant documents...'}
        retrieved_docs = self.retrieve(question)

        # Step 2: Extract sources
        sources = [
            extract_source_metadata(doc, rank=i + 1)
            for i, doc in enumerate(retrieved_docs)
        ]
        yield {'type': 'retrieval', 'content': f'Found {len(sources)} relevant chunks'}

        # Step 3: Format context
        context = "\n\n---\n\n".join(
            f"[Source {i + 1}]: {doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        )

        # Step 4: Stream generation
        yield {'type': 'status', 'content': 'Generating answer...'}

        prompt = self.prompt_template.format(context=context, question=question)

        # Use streaming LLM (provider-aware)
        streaming_llm = get_llm(self.provider, streaming=True)

        full_answer = ""
        for chunk in streaming_llm.stream(prompt):
            if chunk.content:
                full_answer += chunk.content
                yield {'type': 'token', 'content': chunk.content}

        # Step 5: Yield sources
        yield {'type': 'sources', 'content': sources}

        # Step 6: Done
        yield {
            'type': 'done',
            'content': RAGResponse(
                answer=full_answer,
                sources=sources,
                question=question
            )
        }

    def stream_answer_only(self, question: str) -> Iterator[str]:
        """
        Simple streaming that only yields answer tokens.
        Useful for basic streaming implementations.

        Yields:
            str: Individual tokens of the answer
        """
        for event in self.stream_query(question):
            if event['type'] == 'token':
                yield event['content']


# Backward compatibility: create_rag_chain now returns the app
def create_rag_chain():
    """Legacy function - returns RAGApplication for backward compatibility."""
    return RAGApplication()


def run_rag_app(streaming: bool = True, provider: Optional[ModelProvider] = None):
    """
    Runs an interactive loop to query the RAG application.

    Args:
        streaming: Enable streaming responses (default: True)
        provider: Model provider (default: from MODEL_PROVIDER env var)
    """
    try:
        app = RAGApplication(provider=provider)
    except Exception as e:
        print(f"Error initializing RAG application: {e}")
        print("\nTroubleshooting:")
        print("  - Did you run 'python ingest_data.py' first?")
        print("  - For dev mode: Is Ollama running? (ollama serve)")
        print("  - For prod mode: Is ANTHROPIC_API_KEY set?")
        print("  - For openai mode: Is OPENAI_API_KEY set?")
        return

    config = MODEL_CONFIG[app.provider]

    # Display usage instructions
    print("\n" + "=" * 60)
    print("RAG Q&A System")
    print("=" * 60)
    print(f"Provider: {config['description']}")
    print(f"LLM: {config['llm_model']}")
    print(f"Embeddings: {EMBEDDING_MODEL} (HuggingFace)")
    print("-" * 60)
    print("Commands:")
    print("  Type a question to get an answer with sources")
    print("  'sources on/off' - Toggle source display")
    print("  'stream on/off'  - Toggle streaming mode")
    print("  'exit' - Quit the application")
    print(f"\nStreaming: {'ON' if streaming else 'OFF'}")
    print("=" * 60)

    stream_mode = streaming

    while True:
        try:
            question = input("\nQ: ").strip()

            if not question:
                continue

            if question.lower() == 'exit':
                print("Goodbye!")
                break

            # Toggle source display
            if question.lower() == 'sources on':
                global SHOW_SOURCES
                SHOW_SOURCES = True
                print("Source attribution: ON")
                continue
            elif question.lower() == 'sources off':
                SHOW_SOURCES = False
                print("Source attribution: OFF")
                continue

            # Toggle streaming
            if question.lower() == 'stream on':
                stream_mode = True
                print("Streaming: ON")
                continue
            elif question.lower() == 'stream off':
                stream_mode = False
                print("Streaming: OFF")
                continue

            if stream_mode:
                # Streaming mode
                print("\nA: ", end="", flush=True)
                sources = []

                for event in app.stream_query(question):
                    if event['type'] == 'token':
                        print(event['content'], end="", flush=True)
                    elif event['type'] == 'sources':
                        sources = event['content']

                print()  # Newline after answer

                # Show sources if enabled
                if SHOW_SOURCES and sources:
                    response = RAGResponse(answer="", sources=sources, question=question)
                    print(response.format_sources())
            else:
                # Non-streaming mode
                print("\nThinking...")
                response = app.query(question)
                print(f"\n{response}")

        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError processing question: {e}")
            print("Please try again.")


def query_with_sources(question: str) -> RAGResponse:
    """
    Convenience function for programmatic access.

    Example:
        from rag_app import query_with_sources
        response = query_with_sources("What is the PTO policy?")
        print(response.answer)
        for source in response.sources:
            print(f"  - {source.get_source_name()}: {source.get_snippet()}")
    """
    app = RAGApplication()
    return app.query(question)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Q&A Application")
    parser.add_argument(
        "--provider", "-p",
        choices=["dev", "prod", "openai"],
        default=None,
        help="Model provider: dev (HuggingFace+Ollama), prod (OpenAI+Claude), openai (OpenAI+GPT)"
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming responses"
    )

    args = parser.parse_args()

    # Convert string to enum if provided
    provider = None
    if args.provider:
        provider = ModelProvider(args.provider)

    run_rag_app(streaming=not args.no_stream, provider=provider)