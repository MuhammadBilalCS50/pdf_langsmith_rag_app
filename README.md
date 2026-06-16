# PDF RAG App with LangChain, OpenAI, ChromaDB, and LangSmith Tracing

This project reads data from uploaded PDF files, chunks the extracted text, creates OpenAI embeddings, stores them in a local ChromaDB vector store, retrieves relevant chunks for a user query, and generates an answer using a LangChain RAG pipeline.

It also supports LangSmith tracing so you can monitor prompts, retrieval, LLM calls, latency, and chain execution.

## Features

- Upload PDF from frontend
- Extract PDF text using `PyPDFLoader`
- Chunk documents using `RecursiveCharacterTextSplitter`
- Generate embeddings using OpenAI embeddings
- Store vectors persistently in ChromaDB
- Retrieve top-k chunks based on user query
- Generate final answer using OpenAI chat model
- Show retrieved source chunks in the UI
- Enable LangSmith tracing through `.env`

## Project Structure

```text
pdf_langsmith_rag_app/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── rag_pipeline.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── App.css
│       └── main.jsx
├── storage/
│   ├── uploads/
│   └── chroma_db/
├── .env.example
├── requirements.txt
└── README.md
```

## LangSmith Account Setup

1. Go to LangSmith and create an account.
2. Open Settings.
3. Create a new API key.
4. Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
copy .env.example .env
```

5. Add your keys:

```env
OPENAI_API_KEY=your_openai_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=pdf-rag-langsmith-demo
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

When `LANGSMITH_TRACING=true`, LangChain will automatically send traces to the LangSmith project defined in `LANGSMITH_PROJECT`.

## Backend Setup

At project root:

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Backend will run at:

```text
http://127.0.0.1:8000
```

Useful endpoints:

```text
GET  /
POST /upload-pdf
POST /ask
POST /upload-and-ask
```

## Frontend Setup

At project root/frontend:

```bash
npm install
npm run dev
```

Frontend will run at:

```text
http://localhost:5173
```

## How to Use

1. Start the backend.
2. Start the frontend.
3. Open the frontend in your browser.
4. Upload a PDF.
5. Click **Upload & Index PDF**.
6. Ask a question about the PDF.
7. Check LangSmith dashboard to see traces for embedding, retrieval, prompt, and LLM calls.

## Example Questions

```text
Summarize this document.
What are the main findings?
List the key requirements mentioned in the PDF.
What dates, numbers, or metrics are discussed?
```

## Notes

- ChromaDB is persistent. Indexed vectors are saved in `storage/chroma_db`.
- Duplicate PDF indexing is avoided using SHA-256 hash of the uploaded file.
- If you upload the same PDF again, it will return `already_indexed`.
- Keep your `.env` file private and never commit API keys.
