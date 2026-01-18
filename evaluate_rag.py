"""
RAG Evaluation Module using RAGAS Framework

Metrics included:
- Faithfulness: Is the answer grounded in the retrieved context? (no hallucination)
- Answer Relevancy: Does the answer address the question?
- Context Precision: Are retrieved documents relevant to the question?
- Context Recall: Does the context contain info needed to answer?
- Latency: Time taken for retrieval and generation

Usage:
    python evaluate_rag.py
"""

import os
import time
from typing import Optional
from dataclasses import dataclass, field

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document

# --- Configuration (Must match rag_app.py) ---
CHROMA_PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL_NAME = "text-embedding-3-small"
GENERATION_MODEL_NAME = "gpt-3.5-turbo"
DENSE_WEIGHT = 0.5
SPARSE_WEIGHT = 0.5
TOP_K = 4


@dataclass
class LatencyMetrics:
    """Tracks latency for different RAG stages."""
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_time: float = 0.0


@dataclass
class EvaluationResult:
    """Holds all evaluation results."""
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    latency: LatencyMetrics = field(default_factory=LatencyMetrics)
    ragas_scores: dict = field(default_factory=dict)


def create_hybrid_retriever():
    """Creates the hybrid retriever (same as rag_app.py)."""
    embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)

    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_model
    )

    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    all_docs = vectorstore.get()
    documents = []
    for i, content in enumerate(all_docs["documents"]):
        metadata = all_docs["metadatas"][i] if all_docs["metadatas"] else {}
        documents.append(Document(page_content=content, metadata=metadata))

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = TOP_K

    retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[SPARSE_WEIGHT, DENSE_WEIGHT]
    )

    return retriever


def run_rag_with_latency(question: str, retriever, llm) -> tuple[str, list[str], LatencyMetrics]:
    """
    Runs RAG pipeline and captures latency metrics.

    Returns:
        tuple: (answer, contexts, latency_metrics)
    """
    latency = LatencyMetrics()

    # Retrieval phase
    start_retrieval = time.perf_counter()
    docs = retriever.invoke(question)
    latency.retrieval_time = time.perf_counter() - start_retrieval

    contexts = [doc.page_content for doc in docs]
    context_str = "\n\n".join(contexts)

    # Generation phase
    prompt = f"""You are an expert Q&A assistant for a corporate handbook.
Answer the user's question based ONLY on the following context.
If the answer is not found in the context, clearly state that you do not have the information.

Context: {context_str}

Question: {question}"""

    start_generation = time.perf_counter()
    response = llm.invoke(prompt)
    latency.generation_time = time.perf_counter() - start_generation

    latency.total_time = latency.retrieval_time + latency.generation_time

    return response.content, contexts, latency


def evaluate_rag(test_data: list[dict]) -> dict:
    """
    Evaluates the RAG pipeline using RAGAS metrics.

    Args:
        test_data: List of dicts with keys: 'question', 'ground_truth'

    Returns:
        dict with RAGAS scores and latency metrics
    """
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    print("--- Starting RAG Evaluation ---\n")

    # Initialize components
    retriever = create_hybrid_retriever()
    llm = ChatOpenAI(model=GENERATION_MODEL_NAME, temperature=0)

    # Collect results
    questions = []
    answers = []
    contexts_list = []
    ground_truths = []
    latencies = []

    for i, item in enumerate(test_data):
        question = item["question"]
        ground_truth = item["ground_truth"]

        print(f"Evaluating {i+1}/{len(test_data)}: {question[:50]}...")

        answer, contexts, latency = run_rag_with_latency(question, retriever, llm)

        questions.append(question)
        answers.append(answer)
        contexts_list.append(contexts)
        ground_truths.append(ground_truth)
        latencies.append(latency)

        print(f"  Latency - Retrieval: {latency.retrieval_time:.3f}s, "
              f"Generation: {latency.generation_time:.3f}s, "
              f"Total: {latency.total_time:.3f}s")

    # Prepare dataset for RAGAS
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    # Run RAGAS evaluation
    print("\nRunning RAGAS evaluation...")
    ragas_results = evaluate(
        eval_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    # Calculate latency statistics
    avg_retrieval = sum(l.retrieval_time for l in latencies) / len(latencies)
    avg_generation = sum(l.generation_time for l in latencies) / len(latencies)
    avg_total = sum(l.total_time for l in latencies) / len(latencies)

    results = {
        "ragas_scores": {
            "faithfulness": ragas_results["faithfulness"],
            "answer_relevancy": ragas_results["answer_relevancy"],
            "context_precision": ragas_results["context_precision"],
            "context_recall": ragas_results["context_recall"],
        },
        "latency": {
            "avg_retrieval_sec": round(avg_retrieval, 3),
            "avg_generation_sec": round(avg_generation, 3),
            "avg_total_sec": round(avg_total, 3),
        },
        "num_samples": len(test_data),
    }

    return results


def print_results(results: dict):
    """Pretty prints the evaluation results."""
    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)

    print("\n--- RAGAS Metrics (0-1 scale, higher is better) ---")
    for metric, score in results["ragas_scores"].items():
        bar = "#" * int(score * 20) + "-" * (20 - int(score * 20))
        print(f"  {metric:20}: {score:.3f} [{bar}]")

    print("\n--- Latency Metrics ---")
    print(f"  Avg Retrieval Time : {results['latency']['avg_retrieval_sec']:.3f}s")
    print(f"  Avg Generation Time: {results['latency']['avg_generation_sec']:.3f}s")
    print(f"  Avg Total Time     : {results['latency']['avg_total_sec']:.3f}s")

    print(f"\n  Samples evaluated  : {results['num_samples']}")
    print("=" * 60)


# Sample test dataset - customize this for your documents
SAMPLE_TEST_DATA = [
    {
        "question": "What is the company's PTO policy?",
        "ground_truth": "Employees get 20 days of paid time off annually plus 10 national holidays."
    },
    {
        "question": "How many days in advance must PTO requests be submitted?",
        "ground_truth": "PTO requests must be submitted 14 days in advance via Jira."
    },
    {
        "question": "What is the dress code policy?",
        "ground_truth": "The dress code is business casual, allowing high-quality denim and collared shirts. Formal attire is only required for client-facing events."
    },
]


if __name__ == "__main__":
    # Run evaluation with sample data
    # Replace SAMPLE_TEST_DATA with your own test cases
    results = evaluate_rag(SAMPLE_TEST_DATA)
    print_results(results)
