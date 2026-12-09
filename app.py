import io
import os
import time
import math
import re
from collections import Counter
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# Load environment variables
load_dotenv()

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 4


SYSTEM_PROMPT = """You are a helpful document question-answering assistant.
Answer the user's question using ONLY the provided context from the uploaded PDF documents.
Do not use any outside knowledge or make assumptions beyond what is written in the context.
If the answer is not explicitly present in the context, respond with:
"I could not find the answer to that question in the uploaded documents."
Keep your answer clear, accurate, and concise.

<context>
{context}
</context>"""


def get_groq_api_key() -> str:
    """Read the Groq API key from environment variables or Streamlit secrets."""

    api_key = (os.getenv("GROQ_API_KEY") or os.getenv("API_KEY") or "").strip()

    if api_key:
        return api_key

    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def extract_pdf_documents(uploaded_files) -> Tuple[List[Document], List[str]]:
    """Extract text page by page from uploaded PDF files."""

    documents: List[Document] = []
    warnings: List[str] = []

    for uploaded_file in uploaded_files:
        try:
            pdf_bytes = io.BytesIO(uploaded_file.getvalue())
            reader = PdfReader(pdf_bytes)

            if reader.is_encrypted:
                warnings.append(
                    f"'{uploaded_file.name}' is password-protected and was skipped."
                )
                continue

            extracted_pages = 0

            for page_index, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()

                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_index + 1,
                            },
                        )
                    )

                    extracted_pages += 1

            if extracted_pages == 0:
                warnings.append(
                    f"No extractable text found in '{uploaded_file.name}' "
                    "(it may be a scanned/image PDF)."
                )

        except Exception as exc:
            warnings.append(
                f"Could not read '{uploaded_file.name}': {exc}"
            )

    return documents, warnings


def build_vector_store(
    documents: List[Document],
) -> Tuple[List[Document], int]:
    """Split extracted PDF documents into text chunks."""

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    return chunks, len(chunks)


def format_context(docs: List[Document]) -> str:
    """Format retrieved chunks with filename and page metadata."""

    formatted_chunks = []

    for doc in docs:
        source = doc.metadata.get("source", "Unknown file")
        page = doc.metadata.get("page", "?")

        formatted_chunks.append(
            f"[Source: {source} | Page {page}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted_chunks)


def extract_unique_sources(docs: List[Document]) -> List[Tuple[str, str]]:
    """Return unique filename and page pairs."""

    seen = set()
    unique_sources: List[Tuple[str, str]] = []

    for doc in docs:
        source = str(doc.metadata.get("source", "Unknown file"))
        page = str(doc.metadata.get("page", "?"))

        key = (source, page)

        if key not in seen:
            seen.add(key)
            unique_sources.append(key)

    return unique_sources


def tokenize(text: str) -> List[str]:
    """Convert text into lowercase tokens."""

    return re.findall(r"\b\w+\b", text.lower())


def bm25_retrieve(
    question: str,
    documents: List[Document],
    top_k: int,
) -> List[Document]:
    """Retrieve relevant document chunks using BM25 keyword scoring."""

    query_tokens = set(tokenize(question))

    tokenized_docs = [
        tokenize(doc.page_content)
        for doc in documents
    ]

    if not query_tokens or not documents:
        return []

    doc_lengths = [
        len(tokens)
        for tokens in tokenized_docs
    ]

    avgdl = sum(doc_lengths) / len(doc_lengths)

    if avgdl == 0:
        return []

    doc_freq = Counter()

    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))

    k1 = 1.5
    b = 0.75
    total_docs = len(documents)

    scores = []

    for index, tokens in enumerate(tokenized_docs):

        counts = Counter(tokens)

        score = 0.0
        dl = doc_lengths[index]

        for term in query_tokens:

            tf = counts[term]

            if tf == 0:
                continue

            idf = math.log(
                1 + (total_docs - doc_freq[term] + 0.5)
                / (doc_freq[term] + 0.5)
            )

            denominator = tf + k1 * (
                1 - b + b * dl / avgdl
            )

            score += (
                idf * (tf * (k1 + 1)) / denominator
            )

        scores.append((score, index))

    ranked = sorted(scores, reverse=True)

    return [
        documents[index]
        for score, index in ranked[:top_k]
        if score > 0
    ]


def answer_question(
    question: str,
    chunks: List[Document],
    groq_api_key: str,
) -> Tuple[str, List[Document], float]:
    """Retrieve relevant chunks using BM25 and generate an answer via Groq."""

    start_time = time.perf_counter()

    retrieved_docs = bm25_retrieve(
        question,
        chunks,
        TOP_K_RESULTS,
    )

    if not retrieved_docs:
        elapsed = time.perf_counter() - start_time

        return (
            "I could not find the answer to that question in the uploaded documents.",
            [],
            elapsed,
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    llm = ChatGroq(
        api_key=groq_api_key,
        model=DEFAULT_GROQ_MODEL,
        temperature=0,
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "context": format_context(retrieved_docs),
            "question": question,
        }
    )

    elapsed = time.perf_counter() - start_time

    return response.content, retrieved_docs, elapsed


def render_sources(docs: List[Document]) -> None:
    """Display source PDF filenames, page numbers, and excerpts."""

    if not docs:
        return

    unique_sources = extract_unique_sources(docs)

    source_labels = [
        f"`{name}` (Page {page})"
        for name, page in unique_sources
    ]

    st.markdown(
        "**Sources:** " + ", ".join(source_labels)
    )

    with st.expander("View retrieved source excerpts"):

        for idx, doc in enumerate(docs, start=1):

            source = doc.metadata.get("source", "Unknown file")
            page = doc.metadata.get("page", "?")

            st.markdown(
                f"**{idx}. {source} — Page {page}**"
            )

            st.caption(doc.page_content)


def init_session_state() -> None:
    """Initialize Streamlit session state."""

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []

    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = {
            "pages": 0,
            "chunks": 0,
        }

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def main() -> None:
    """Run the Streamlit PDF Question Answering application."""

    st.set_page_config(
        page_title="PDF Question Answering System (RAG)",
        page_icon="📄",
        layout="wide",
    )

    init_session_state()

    st.title("📄 PDF Question Answering System")

    st.caption(
        "Upload multiple PDFs, split them into text chunks, "
        "retrieve relevant passages using BM25 keyword search, "
        "and generate grounded answers powered by Groq."
    )

    groq_api_key = get_groq_api_key()

    with st.sidebar:

        st.header("Document Setup")

        if not groq_api_key:
            st.error(
                "Missing `GROQ_API_KEY`. Add it to your `.env` file "
                "(see `.env.example`) and restart the app."
            )
        else:
            st.success("Groq API key detected.")

        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        process_clicked = st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        if process_clicked and uploaded_files:

            with st.spinner(
                "Extracting text, splitting documents, and building BM25 index..."
            ):

                documents, warnings = extract_pdf_documents(
                    uploaded_files
                )

                for warning in warnings:
                    st.warning(warning)

                if not documents:

                    st.error(
                        "No text could be extracted from the uploaded PDFs."
                    )

                else:

                    try:

                        chunks, chunk_count = build_vector_store(
                            documents
                        )

                        st.session_state.vector_store = chunks

                        st.session_state.indexed_files = [
                            f.name for f in uploaded_files
                        ]

                        st.session_state.doc_stats = {
                            "pages": len(documents),
                            "chunks": chunk_count,
                        }

                        st.session_state.chat_history = []

                        st.success(
                            f"Indexed {len(documents)} page(s) "
                            f"into {chunk_count} chunks!"
                        )

                    except Exception as exc:

                        st.error(
                            f"Failed to index documents: {exc}"
                        )

        if st.session_state.vector_store is not None:

            st.divider()

            st.subheader("Indexed Knowledge Base")

            stats = st.session_state.doc_stats

            st.write(
                f"**Files:** {len(st.session_state.indexed_files)} | "
                f"**Pages:** {stats['pages']} | "
                f"**Chunks:** {stats['chunks']}"
            )

            for filename in st.session_state.indexed_files:
                st.markdown(f"- `{filename}`")

            if st.session_state.chat_history and st.button(
                "Clear Chat History",
                use_container_width=True,
            ):

                st.session_state.chat_history = []
                st.rerun()

    if st.session_state.vector_store is None:

        st.info(
            "Upload one or more PDF files in the sidebar "
            "and click **Process Documents** to begin."
        )

        return

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                if "elapsed" in message:
                    st.caption(
                        f"Response time: {message['elapsed']:.2f}s"
                    )

                render_sources(
                    message.get("sources", [])
                )

    question = st.chat_input(
        "Ask a question based on your uploaded PDFs..."
    )

    if question:

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        if not groq_api_key:

            error_msg = (
                "Cannot generate an answer because "
                "`GROQ_API_KEY` is not set in `.env`."
            )

            with st.chat_message("assistant"):
                st.error(error_msg)

            return

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    answer, retrieved_docs, elapsed = answer_question(
                        question=question,
                        chunks=st.session_state.vector_store,
                        groq_api_key=groq_api_key,
                    )

                    st.markdown(answer)

                    st.caption(
                        f"Response time: {elapsed:.2f}s"
                    )

                    render_sources(retrieved_docs)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "elapsed": elapsed,
                            "sources": retrieved_docs,
                        }
                    )

                except Exception as exc:

                    st.error(
                        f"Error generating answer from Groq API: {exc}. "
                        "Please verify your GROQ_API_KEY and internet connection."
                    )


if __name__ == "__main__":
    main()