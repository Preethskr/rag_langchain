import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# --- MODEL CONFIGURATION ---
# Must match ingest_data.py
MODEL_SOURCE = "HUGGINGFACE"
# ---------------------------

# --- Configuration Constants ---
CHROMA_PERSIST_DIR = "./chroma_db"

# Define the Prompt Template
SYSTEM_PROMPT = (
    "You are an expert Q&A assistant for corporate documents. "
    "Use the following context to answer the user's question concisely and accurately. "
    "If you don't know the answer based on the provided context, state that you don't know. "
    "Do not make up information."
    "\n\nContext:\n{context}"
)
PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def format_docs(docs):
    """Formats the retrieved documents into a single string for the context window."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain():
    # 1. API Key Check (Only needed for OpenAI)
    if MODEL_SOURCE == "OPENAI":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set. Please set it.")

    # 2. Define the Embedding Model (Must match the one used for ingestion!)
    print(f"1. Loading vector store using {MODEL_SOURCE} embeddings...")

    if MODEL_SOURCE == "HUGGINGFACE":
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings
        embedding_model = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            encode_kwargs={'normalize_embeddings': True}
        )

        # Define LLM (Generation Model) for HuggingFace/Local
        from langchain_community.chat_models import ChatOllama
        llm = ChatOllama(model="llama3:8b", temperature=0)

    elif MODEL_SOURCE == "OPENAI":
        from langchain_openai import OpenAIEmbeddings, ChatOpenAI
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    else:
        raise ValueError(f"Invalid MODEL_SOURCE: {MODEL_SOURCE}")

    # Load Chroma using the correct embedding function
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_model
    )
    retriever = vectorstore.as_retriever(k=3)  # Retrieve the top 3 most relevant chunks

    # 3. Construct the RAG Chain using LangChain Expression Language (LCEL)
    rag_chain = (
            {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
            | PROMPT
            | llm
            | StrOutputParser()
    )

    return rag_chain


def main():
    if not os.path.exists(CHROMA_PERSIST_DIR):
        print("Error: Vector store not found. Please run 'python ingest_data.py' first.")
        return

    rag_chain = create_rag_chain()

    print("\n--- RAG Q&A System Initialized ---")
    print("Model Source:", MODEL_SOURCE)
    print("Ask a question about the document:")

    while True:
        question = input("You: ")
        if question.lower() in ["exit", "quit"]:
            break
        if not question.strip():
            continue

        print("Thinking...")

        # Invoke the chain
        response = rag_chain.invoke(question)

        print(f"\nAI: {response}\n")


if __name__ == "__main__":
    main()