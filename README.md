# Enhanced RAG-Based PDF Question Answering System

An enhanced Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions based on their content.

This project uses **BM25 keyword-based retrieval** to find relevant document chunks and the **Groq API** to generate answers grounded in the retrieved context.

## Features

- PDF document upload and text extraction.
- Page-aware document processing.
- Text chunking using LangChain.
- BM25-based keyword retrieval.
- AI-generated answers using Groq LLM.
- Source citations with PDF filename and page number.
- Fallback response when relevant information is not found.
- Streamlit-based interactive interface.
- API key management using environment variables.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Integration | Groq API |
| Retrieval Method | BM25 Keyword Retrieval |
| Document Processing | PyPDF |
| Text Chunking | LangChain |
| Environment Management | python-dotenv |

## How It Works

1. The user uploads a PDF document.
2. The application extracts text from the PDF while maintaining page information.
3. Extracted text is divided into smaller chunks.
4. BM25 retrieves relevant chunks based on the user's question.
5. The retrieved context is passed to the Groq LLM.
6. The LLM generates an answer using the available document context.
7. The application displays the answer along with source information.

## Project Structure

```text
RAG-Project-New/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── LICENSE
└── Artifacts/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Lavkumarjha/Enhanced-rag-pdf-question-answering.git
cd Enhanced-rag-pdf-question-answering
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API Key

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never upload your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## Testing

The application was tested with:

- PDF upload and document processing.
- Questions whose answers are available in the uploaded PDF.
- Source filename and page number verification.
- Questions whose answers are not available in the uploaded document.

## Retrieval Approach

This version uses **BM25 keyword-based retrieval**, not embedding-based semantic vector search.

BM25 ranks document chunks according to keyword relevance. The retrieved chunks are then provided to the Groq language model to generate context-grounded answers.

## Original Project Attribution

This repository is an adapted and enhanced version of an existing open-source project:

Original Repository:
https://github.com/KalyanM45/Question-Answering-System-using-RAG

The original project author and applicable open-source license are acknowledged. This version includes modifications to the retrieval approach, dependencies, and application configuration.

## License

This project retains the GNU General Public License v3.0 (GPL-3.0) license. See the `LICENSE` file for details.