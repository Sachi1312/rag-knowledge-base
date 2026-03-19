from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from supabase import create_client
from dotenv import load_dotenv
import os
import sys

# ── Load environment variables ──
load_dotenv()

# ── Initialize Supabase ──
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

# ── Load the embedding model locally ──
# Why locally? sentence-transformers runs on your machine for free
# No API calls needed for embeddings — saves cost and is faster
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
# Why this model? It produces 384-dimensional vectors
# and is fast, lightweight, and accurate for semantic search


# ──────────────────────────────────────────────
# STEP 1: LOAD DOCUMENT
# Supports PDF, TXT, DOCX
# Why different loaders? Each file type needs
# different parsing logic to extract clean text
# ──────────────────────────────────────────────
def load_document(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    
    documents = loader.load()
    print(f"Loaded {len(documents)} pages/sections from {file_path}")
    return documents


# ──────────────────────────────────────────────
# STEP 2: CHUNK THE DOCUMENT
# Why chunk? You can't embed an entire PDF at once
# Smaller chunks = more precise retrieval
# chunk_size=500 = ~500 characters per chunk
# chunk_overlap=50 = chunks share 50 chars at edges
# Why overlap? So context isn't lost at chunk boundaries
# ──────────────────────────────────────────────
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
        # Why these separators? Split at paragraphs first,
        # then sentences, then words — keeps meaning intact
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


# ──────────────────────────────────────────────
# STEP 3: EMBED AND STORE
# Convert each chunk to a vector and save to Supabase
# ──────────────────────────────────────────────
def embed_and_store(chunks, file_name):
    print(f"Embedding {len(chunks)} chunks...")
    
    # Extract just the text from each chunk
    texts = [chunk.page_content for chunk in chunks]
    
    # Convert all texts to vectors in one batch
    # Why batch? Much faster than one at a time
    embeddings = embedder.encode(texts, show_progress_bar=True)
    
    # Store each chunk + its vector in Supabase
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        supabase.table("documents").insert({
            "content": chunk.page_content,
            "metadata": {
                "source": file_name,
                "page": chunk.metadata.get("page", 0)
            },
            # Convert numpy array to Python list for JSON storage
            "embedding": embedding.tolist()
        }).execute()
    
    print(f"Stored {len(chunks)} chunks in Supabase!")


# ──────────────────────────────────────────────
# MAIN: Run the full ingestion pipeline
# Usage: python ingest.py your_file.pdf
# ──────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_file>")
        print("Supported: .pdf, .txt, .docx")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)
    
    print(f"\nIngesting: {file_path}")
    
    # Run the pipeline
    documents = load_document(file_path)
    chunks = chunk_documents(documents)
    embed_and_store(chunks, os.path.basename(file_path))
    
    print("\nDone! Your document is ready to be queried.")
