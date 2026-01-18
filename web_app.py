"""
Streamlit Web UI for RAG Application

Features:
- Chat interface with streaming responses
- Source attribution with expandable details
- Configurable settings sidebar
- Chat history

Run with: streamlit run web_app.py
"""

import streamlit as st
from pathlib import Path
import os

# Must be first Streamlit command
st.set_page_config(
    page_title="RAG Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import RAG components (after st.set_page_config)
from rag_app import RAGApplication, RAGResponse, Source, CHROMA_PERSIST_DIR, ModelProvider, MODEL_CONFIG


# --- Custom CSS ---
st.markdown("""
<style>
    .source-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
    }
    .source-title {
        font-weight: bold;
        color: #1f77b4;
    }
    .source-snippet {
        font-style: italic;
        color: #555;
        margin-top: 5px;
    }
    .stChatMessage {
        padding: 10px;
    }
    .status-message {
        color: #888;
        font-size: 0.9em;
    }
</style>
""", unsafe_allow_html=True)


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "app" not in st.session_state:
    st.session_state.app = None

if "sources_history" not in st.session_state:
    st.session_state.sources_history = {}


# --- Helper Functions ---
def initialize_app(provider: ModelProvider):
    """Initialize the RAG application with specified provider."""
    if not os.path.exists(CHROMA_PERSIST_DIR):
        return None, "Vector store not found. Please run `python ingest_data.py` first."

    # Check for required API keys based on provider
    if provider == ModelProvider.PROD and not os.environ.get("ANTHROPIC_API_KEY"):
        return None, "ANTHROPIC_API_KEY not set. Please enter your Anthropic API key."

    if provider == ModelProvider.OPENAI and not os.environ.get("OPENAI_API_KEY"):
        return None, "OPENAI_API_KEY not set. Please enter your OpenAI API key."

    try:
        app = RAGApplication(provider=provider)
        return app, None
    except Exception as e:
        return None, f"Error initializing app: {str(e)}"


def format_source_card(source: Source, index: int) -> str:
    """Format a source as an expandable card."""
    page_info = f" (Page {source.page_number})" if source.page_number else ""
    return f"""
**Source #{index}: {source.get_source_name()}**{page_info}

> {source.get_snippet(300)}
"""


# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ Settings")

    # Model Provider Selection
    provider_options = {
        "dev": "Dev (Ollama - Local/Free)",
        "prod": "Prod (Claude)",
        "openai": "OpenAI (GPT-4o)"
    }

    # Get default from environment or use 'dev'
    default_provider = os.environ.get("MODEL_PROVIDER", "dev").lower()
    default_index = list(provider_options.keys()).index(default_provider) if default_provider in provider_options else 0

    selected_provider = st.selectbox(
        "Model Provider",
        options=list(provider_options.keys()),
        format_func=lambda x: provider_options[x],
        index=default_index,
        help="dev=Ollama (local), prod=Claude, openai=GPT-4o"
    )

    # Show appropriate API key input based on provider
    if selected_provider == "prod":
        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            help="Required for Claude"
        )
        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key
    elif selected_provider == "openai":
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
            help="Required for GPT-4o"
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        st.caption("Using local Ollama (no API key needed)")
        st.caption("Make sure Ollama is running: `ollama serve`")

    st.divider()

    # Display settings
    show_sources = st.toggle("Show Sources", value=True, help="Display source documents used for answers")
    streaming_enabled = st.toggle("Enable Streaming", value=True, help="Stream responses token by token")

    st.divider()

    # App status
    st.subheader("📊 Status")

    # Convert selected provider string to enum
    provider_enum = ModelProvider(selected_provider)

    # Check if provider changed - reinitialize if so
    if "current_provider" not in st.session_state:
        st.session_state.current_provider = None

    provider_changed = st.session_state.current_provider != selected_provider

    if st.session_state.app is None or provider_changed:
        with st.spinner("Initializing RAG system..."):
            app, error = initialize_app(provider_enum)
            if error:
                st.error(error)
                st.session_state.app = None
            else:
                st.session_state.app = app
                st.session_state.current_provider = selected_provider
                config = MODEL_CONFIG[provider_enum]
                st.success(f"Ready: {config['llm_model']}")
    else:
        config = MODEL_CONFIG[provider_enum]
        st.success(f"Ready: {config['llm_model']}")

    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.sources_history = {}
        st.rerun()

    st.divider()

    # Info
    st.caption("Built with LangChain + ChromaDB")
    st.caption("Hybrid Search: BM25 + Dense Retrieval")


# --- Main Content ---
st.title("📚 RAG Q&A System")
st.caption("Ask questions about your documents with source attribution")

# Display chat history
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources for assistant messages
        if message["role"] == "assistant" and show_sources:
            msg_id = f"msg_{i}"
            if msg_id in st.session_state.sources_history:
                sources = st.session_state.sources_history[msg_id]
                if sources:
                    with st.expander(f"📎 View Sources ({len(sources)} documents)", expanded=False):
                        for idx, source in enumerate(sources, 1):
                            st.markdown(format_source_card(source, idx))
                            st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Check if app is initialized
    if st.session_state.app is None:
        st.error("RAG system not initialized. Please check your settings.")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            if streaming_enabled:
                # Streaming response
                status_placeholder = st.empty()
                response_placeholder = st.empty()

                full_response = ""
                sources = []

                try:
                    for event in st.session_state.app.stream_query(prompt):
                        if event['type'] == 'status':
                            status_placeholder.caption(f"_{event['content']}_")
                        elif event['type'] == 'retrieval':
                            status_placeholder.caption(f"_{event['content']}_")
                        elif event['type'] == 'token':
                            full_response += event['content']
                            response_placeholder.markdown(full_response + "▌")
                        elif event['type'] == 'sources':
                            sources = event['content']
                        elif event['type'] == 'done':
                            status_placeholder.empty()
                            response_placeholder.markdown(full_response)

                    # Store message and sources
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    msg_id = f"msg_{len(st.session_state.messages) - 1}"
                    st.session_state.sources_history[msg_id] = sources

                    # Show sources
                    if show_sources and sources:
                        with st.expander(f"📎 View Sources ({len(sources)} documents)", expanded=False):
                            for idx, source in enumerate(sources, 1):
                                st.markdown(format_source_card(source, idx))
                                st.divider()

                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

            else:
                # Non-streaming response
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.app.query(prompt)
                        st.markdown(response.answer)

                        # Store message and sources
                        st.session_state.messages.append({"role": "assistant", "content": response.answer})
                        msg_id = f"msg_{len(st.session_state.messages) - 1}"
                        st.session_state.sources_history[msg_id] = response.sources

                        # Show sources
                        if show_sources and response.sources:
                            with st.expander(f"📎 View Sources ({len(response.sources)} documents)", expanded=False):
                                for idx, source in enumerate(response.sources, 1):
                                    st.markdown(format_source_card(source, idx))
                                    st.divider()

                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")


# --- Footer ---
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("💡 Tip: Toggle 'Show Sources' to see which documents were used")
with col2:
    st.caption("⚡ Streaming mode shows responses as they're generated")
with col3:
    st.caption("🔍 Hybrid search combines keyword + semantic matching")
