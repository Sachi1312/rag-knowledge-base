# RAG Knowledge Base

Chat with your own PDFs, documents, and knowledge base. Instead of guessing, the AI looks up the right answer from your documents first via vector similarity search. The single most in-demand AI engineering skill used by every serious company deploying AI.

## How It Works

1. Ingest your documents — PDF, DOCX, or TXT files are loaded and split into chunks
2. Each chunk is converted into a vector (embedding) using a local sentence transformer model
3. Vectors are stored in Supabase via pgvector
4. When you ask a question, it is also converted into a vector
5. The app searches for the most similar chunks using vector similarity search
6. The retrieved chunks are passed to Groq AI along with your question
7. AI answers strictly from the retrieved context — no hallucination

## Core Concepts

**Embeddings** — Text is converted into numbers (vectors) that represent meaning. Similar sentences produce similar vectors, enabling semantic search beyond simple keyword matching.

**Chunking** — Documents are split into smaller pieces of 500 characters with 50 character overlap. Smaller chunks produce more precise retrieval results.

**Vector Similarity Search** — pgvector finds the most semantically similar chunks to your question by comparing vectors using cosine similarity.

**RAG (Retrieval Augmented Generation)** — Instead of relying on training data, the AI is grounded in your documents. It retrieves relevant context first, then generates an answer from that context only.

**Context Window Management** — Only the most relevant chunks are passed to the AI, keeping token usage efficient and answers accurate.

## Tech Stack

- Flask — Python web framework
- Groq API — Llama 3.3 70B for answer generation
- Supabase — PostgreSQL database with pgvector extension
- sentence-transformers — Local embedding model (all-MiniLM-L6-v2)
- LangChain — Document loading and text splitting
- PyPDF — PDF parsing

## Getting Started

### 1. Clone the repository
```
git clone https://github.com/Sachi1312/rag-knowledge-base.git
cd rag-knowledge-base
```

### 2. Install dependencies
```
pip install flask groq supabase python-dotenv langchain langchain-community langchain-text-splitters pypdf sentence-transformers docx2txt
```

### 3. Set up Supabase

Enable pgvector and create the documents table by running the SQL from the setup section in your Supabase SQL Editor.

### 4. Create .env file
```
GROQ_API_KEY=your_groq_api_key_here
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_service_role_key
```

### 5. Ingest your documents
```
python ingest.py path/to/your/file.pdf
python ingest.py path/to/your/notes.txt
python ingest.py path/to/your/document.docx
```

### 6. Run the app
```
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Project Structure
```
rag-knowledge-base/
├── app.py              # Flask backend and RAG pipeline
├── ingest.py           # Document ingestion pipeline
├── templates/
│   └── index.html      # Chat UI with markdown rendering
├── .env                # API keys (never commit this)
├── .gitignore
└── README.md
```

## Supported File Types

- PDF (.pdf)
- Word Documents (.docx)
- Plain Text (.txt)

## Notes

- You can ingest multiple documents — the app searches across all of them
- Each answer includes a source tag showing which document it came from
- If the answer is not found in your documents, the AI will say so rather than making something up


