
import streamlit as st
import pandas as pd

from config import LLM_MODEL, EMBEDDING_MODEL, TOP_K
from document_loader import load_documents
from vector_store import split_documents, create_vector_store
from rag_pipeline import generate_answer
from test_generator import generate_test_cases


# Page configuration
st.set_page_config(
    page_title="Intelligent QA Assistant",
    page_icon="📚",
    layout="wide"
)


# Initialize session state
defaults = {
    "vector_store": None,
    "messages": [],
    "processed_files": [],
    "chunk_count": 0,
    "test_cases": [],
    "test_sources": [],
    "response_times": [],
    "upload_version": 0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# Custom styling
st.html("""
<style>

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border: 1px solid #A8BEAE;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.05);
}

[data-testid="stMetricValue"] {
    font-weight: 700;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #A8BEAE;
}

.stButton > button {
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}

.stButton > button:hover {
    box-shadow: 0 4px 12px rgba(40, 122, 70, 0.15);
}

[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #A8BEAE;
    border-radius: 12px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #A8BEAE;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 10px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    padding: 12px 16px;
}

[data-testid="stExpander"] {
    border-radius: 10px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #A8BEAE;
    border-radius: 10px;
    overflow: hidden;
}

.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
}

</style>
""")


# Display source references
def display_sources(sources):

    if not sources:
        return

    with st.expander("View retrieved document sources"):

        for source in sources:

            page = source.get("page")

            page_text = (
                f" — Page {page}"
                if page is not None
                else ""
            )

            st.markdown(
                f"**[{source['reference']}] "
                f"{source['source']}{page_text}**"
            )

            st.text(source["content"])

            st.divider()



# Main application heading
st.html("""
<div style="
    background: linear-gradient(135deg, #123B2A, #287A46);
    padding: 28px 32px;
    border-radius: 16px;
    margin-bottom: 20px;
">
    <h1 style="
        color: #FFFFFF;
        margin: 0;
        padding: 0;
        font-size: 34px;
        font-weight: 700;
    ">
        Intelligent QA Assistant
    </h1>

    <p style="
        color: #DCEBE0;
        margin: 12px 0 0 0;
        font-size: 16px;
    ">
        AI-powered Software Requirements Analysis
        &amp; Test Case Generation
    </p>

    <p style="
        color: #B8D7C5;
        font-size: 13px;
        margin: 12px 0 0 0;
    ">
        Ollama &bull; LangChain &bull; FAISS &bull; Local AI
    </p>
</div>
""")

# Sidebar
with st.sidebar:

    st.header("Document Management")

    st.success("Local AI — No API Key Required")

    st.write("**LLM:**", LLM_MODEL)
    st.write("**Embeddings:**", EMBEDDING_MODEL)

    uploaded_files = st.file_uploader(
        "Upload requirements or testing documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"uploads_{st.session_state.upload_version}"
    )

    top_k = st.slider(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=10,
        value=TOP_K
    )

    if st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one document."
            )

        else:

            try:

                with st.spinner(
                    "Extracting and indexing documents..."
                ):

                    documents = load_documents(
                        uploaded_files
                    )

                    if not documents:

                        raise ValueError(
                            "No readable text was found."
                        )

                    chunks = split_documents(documents)

                    new_store = create_vector_store(
                        chunks
                    )

                    # Update only after successful indexing
                    st.session_state.vector_store = new_store

                    st.session_state.chunk_count = len(
                        chunks
                    )

                    st.session_state.processed_files = [
                        file.name
                        for file in uploaded_files
                    ]

                    st.session_state.messages = []
                    st.session_state.test_cases = []
                    st.session_state.test_sources = []
                    st.session_state.response_times = []

                st.success(
                    "Documents processed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

    if st.session_state.processed_files:

        st.subheader("Active Documents")

        for file_name in st.session_state.processed_files:
            st.write(f"📄 {file_name}")

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.response_times = []
        st.rerun()

    if st.button(
        "Reset Application",
        use_container_width=True
    ):

        for key, value in defaults.items():

            if key != "upload_version":
                st.session_state[key] = value

        st.session_state.upload_version += 1
        st.rerun()


# Dashboard metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Documents",
    len(st.session_state.processed_files)
)

col2.metric(
    "Indexed Chunks",
    st.session_state.chunk_count
)

question_count = sum(
    message["role"] == "user"
    for message in st.session_state.messages
)

col3.metric(
    "Questions Asked",
    question_count
)

times = st.session_state.response_times

average_time = (
    sum(times) / len(times)
    if times else 0
)

col4.metric(
    "Avg. Response Time",
    f"{average_time:.2f}s"
)


# Application tabs
qa_tab, testing_tab, about_tab = st.tabs([
    "💬 Document Q&A",
    "🧪 Test Case Generator",
    "ℹ️ About Project"
])


# Question-answering tab


if st.session_state.vector_store is None:

        st.html("""
        <div style="
            border: 1px solid #A8BEAE;
            border-radius: 16px;
            padding: 40px 20px;
            text-align: center;
            margin-top: 15px;
            margin-bottom: 20px;
        ">
            <div style="font-size: 45px;">
                📄
            </div>

            <h2 style="margin-top: 15px;">
                Start exploring your documents
            </h2>

            <p style="opacity: 0.8;">
                Upload a software requirements document
                or testing manual to get started.
            </p>

            <p style="
                color: #287A46;
                font-weight: 600;
            ">
                Upload → Process → Ask Questions
            </p>
        </div>
        """)



    # Display conversation history
for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                display_sources(
                    message.get("sources", [])
                )

                if "response_time" in message:

                    st.caption(
                        f"Response time: "
                        f"{message['response_time']:.2f}s"
                    )

question = st.chat_input(
        "Ask a question about your documents...",
        disabled=(
            st.session_state.vector_store is None
        )
    )

if question:

        history = list(
            st.session_state.messages
        )

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Retrieving relevant information..."
                ):

                    result = generate_answer(
                        question=question,
                        vector_store=(
                            st.session_state.vector_store
                        ),
                        history=history,
                        k=top_k
                    )

                st.markdown(result["answer"])

                display_sources(result["sources"])

                st.caption(
                    f"Response time: "
                    f"{result['response_time']:.2f}s"
                )

                st.session_state.response_times.append(
                    result["response_time"]
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "response_time": result["response_time"]
                })

                st.rerun()

            except Exception as error:

                st.error(
                    f"Answer generation failed: {error}"
                )


# Test case generation tab
with testing_tab:

    st.header("Automatic Test Case Generator")

    st.write(
        "Generate requirement-based positive, "
        "negative and boundary-value test cases."
    )

    module = st.text_input(
        "Enter module name",
        placeholder="Example: Login, Payment, Registration"
    )

    number_of_cases = st.slider(
        "Maximum number of test cases",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button(
        "Generate Test Cases",
        type="primary",
        disabled=(
            st.session_state.vector_store is None
        )
    ):

        if not module.strip():

            st.warning("Please enter a module name.")

        else:

            st.session_state.test_cases = []
            st.session_state.test_sources = []

            try:

                with st.spinner(
                    "Analyzing software requirements..."
                ):

                    cases, sources = generate_test_cases(
                        module=module,
                        vector_store=(
                            st.session_state.vector_store
                        ),
                        number_of_cases=number_of_cases
                    )

                    st.session_state.test_cases = cases
                    st.session_state.test_sources = sources

                if cases:

                    st.success(
                        f"Generated {len(cases)} test cases."
                    )

                else:

                    st.warning(
                        "Insufficient requirements or "
                        "no valid test cases generated."
                    )

            except Exception as error:

                st.error(str(error))

    if st.session_state.test_cases:

        df = pd.DataFrame(
            st.session_state.test_cases
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Download Test Cases as CSV",
            data=csv_data,
            file_name="generated_test_cases.csv",
            mime="text/csv"
        )

        display_sources(
            st.session_state.test_sources
        )

        st.caption(
            "Review generated test cases and source "
            "references before using them."
        )


# About project tab
with about_tab:

    st.header("About This Project")

    st.markdown(
        """
        ### RAG-Based Intelligent QA Assistant

        This application uses Retrieval-Augmented
        Generation to answer questions about software
        requirements and testing documents.

        ### Technology Stack

        - Python
        - Ollama
        - Llama 3.2
        - Nomic Embed Text
        - LangChain
        - FAISS
        - Streamlit

        ### Key Features

        - Local document processing
        - Semantic similarity search
        - Context-aware question answering
        - Conversational memory
        - Document source references
        - Automatic test case generation
        - CSV export
        - Response time monitoring

        ### Privacy

        The configured AI models run locally.
        Document content is not sent to a cloud LLM API.

        ### Limitations

        Generated answers and test cases require
        verification against the original documents.
        """
    )
