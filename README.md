# Question-Answering-System-using-RAG

By [<b>Hema Kalyan Murapaka</b>](https://hemakalyan.netlify.app)

Connect with me on social media and explore my work:

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/hemakalyan)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/KalyanM45)
[![Medium](https://img.shields.io/badge/Medium-Follow-03a57a?style=flat-square&logo=medium)](https://medium.com/@kalyan45)
[![Twitter](https://img.shields.io/twitter/follow/KalyanM45?style=social)](https://x.com/mhemakalyan)
[![Sponsor Hema Kalyan Murapaka](https://img.shields.io/badge/Sponsor-Hema_Kalyan-28a745?style=flat-square&logo=github-sponsors)](https://github.com/sponsors/KalyanM45)

**Special Thanks to GitHub Sponsors**

## About The Project

The **PDF Question Answering System** is a Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **Hugging Face**, **FAISS**, and the **Groq API**. Users can upload multiple PDF documents, index their contents into a local FAISS vector database using `sentence-transformers` embeddings, and ask natural-language questions whose answers are strictly grounded in the uploaded documents—complete with **source PDF filenames and page numbers**.

### Key Features

- **Multi-PDF Upload**: Upload and index one or more PDF files directly from the Streamlit sidebar.
- **Page-Aware Text Extraction**: Extracts text page by page using `pypdf` while preserving filename and page-number metadata.
- **Semantic Chunking & Vector Search**: Splits text with `RecursiveCharacterTextSplitter`, generates local embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and performs similarity search using `FAISS`.
- **Grounded Groq Inference**: Uses `ChatGroq` (`llama-3.1-8b-instant` by default) with a strict context-only prompt so answers rely solely on uploaded PDFs.
- **Source Citations**: Displays the exact PDF filenames, page numbers, and retrieved excerpts alongside each answer.
- **Clean Error Handling & Feedback**: Includes loading spinners, API key validation, and clear warnings for encrypted or image-only PDFs.

## Tech Stack

- **Frontend / UI**: Streamlit
- **Orchestration**: LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`)
- **PDF Parsing**: PyPDF (`pypdf`)
- **Embeddings**: Hugging Face (`langchain-huggingface`, `sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Store**: FAISS (`faiss-cpu`)
- **LLM Inference**: Groq API (`langchain-groq`)
- **Environment Management**: `python-dotenv`

## Project Structure

```text
.
├── Artifacts/              # Sample PDF assets
├── .env.example            # Environment variable template
├── .gitignore
├── app.py                  # Streamlit RAG application
├── LICENSE                 # GNU GPL v3.0 License
├── README.md
└── requirements.txt        # Python dependencies
```

## Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/KalyanMurapaka45/Question-Answering-System-using-RAG.git
cd Question-Answering-System-using-RAG
```

### 2. Create and Activate a Virtual Environment (Recommended)

Using `venv`:

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API Key

1. Create a free API key from [Groq Console](https://console.groq.com/keys).
2. Copy `.env.example` to `.env`:
   - **Windows (PowerShell):**
     ```powershell
     Copy-Item .env.example .env
     ```
   - **macOS / Linux:**
     ```bash
     cp .env.example .env
     ```
3. Open `.env` and replace the placeholder with your actual key:
   ```dotenv
   GROQ_API_KEY=your_groq_api_key_here
   ```
   *(Optional)* You can also set `GROQ_MODEL=llama-3.3-70b-versatile` in `.env` if you want to override the default `llama-3.1-8b-instant` model.

> **Note:** Never commit your `.env` file or hardcode API keys in source code.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`), upload one or more PDFs in the sidebar, click **Process Documents**, and start asking questions.

### Deploying on Streamlit Community Cloud (Linux)

- Compatible with **Python 3.11** and **Python 3.12** on Linux (including Streamlit Community Cloud).
- Set the main file path to `app.py` and add `GROQ_API_KEY = "your_groq_api_key_here"` under **App Settings -> Secrets** (or as an environment variable).

## Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

- **Report bugs**: If you encounter any bugs, please open an issue describing the problem.
- **Contribute code**:
  1. Fork the Project
  2. Create your Feature Branch
  3. Commit your Changes
  4. Push to the Branch
  5. Open a Pull Request
- **Suggestions**: Open an issue explaining any updates or improvements you would like to see.

#### Don't forget to give the project a star! Thanks again!

## License

This project is licensed under the [Open Source Initiative (OSI)](https://opensource.org/) approved GNU General Public License v3.0 License - see the [LICENSE](LICENSE) file for details.

## Contact Details

Hema Kalyan Murapaka - [kalyanmurapaka274@gmail.com](mailto:kalyanmurapaka274@gmail.com)

## Acknowledgements

We'd like to extend our gratitude to all individuals and organizations who have played a role in the development and success of this project. Your support, whether through contributions, inspiration, or encouragement, has been invaluable. Thank you for being a part of our journey.
