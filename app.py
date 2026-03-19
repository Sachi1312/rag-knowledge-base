from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
from supabase import create_client
from groq import Groq
from dotenv import load_dotenv
import os

# ── Load environment variables ──
load_dotenv()

app = Flask(__name__)

# ── Initialize all services ──
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

# ── Load the same embedding model used during ingestion ──
# Why the same model? Vectors must be from the same model
# to be comparable — different models produce incompatible vectors
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ──────────────────────────────────────────────
# STEP 1: EMBED THE QUESTION
# Convert the user's question to a vector
# so we can find similar chunks in Supabase
# ──────────────────────────────────────────────
def embed_question(question):
    return embedder.encode(question).tolist()


# ──────────────────────────────────────────────
# STEP 2: RETRIEVE RELEVANT CHUNKS
# Search Supabase for the most similar chunks
# to the question using vector similarity
# ──────────────────────────────────────────────
def retrieve_chunks(question_embedding, match_count=5):
    result = supabase.rpc("match_documents", {
        "query_embedding": question_embedding,
        "match_count": match_count
    }).execute()
    return result.data


# ──────────────────────────────────────────────
# STEP 3: GENERATE ANSWER
# Send the question + retrieved chunks to Groq
# AI answers ONLY from the provided context
# This prevents hallucination!
# ──────────────────────────────────────────────
def generate_answer(question, chunks):
    # Build context from retrieved chunks
    context = "\n\n".join([chunk["content"] for chunk in chunks])
    
    # Build source references
    sources = list(set([
        chunk["metadata"].get("source", "Unknown")
        for chunk in chunks
    ]))
    
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """You are a helpful assistant that answers questions 
                based ONLY on the provided context. 
                If the answer is not in the context, say 
                "I could not find this information in the documents."
                Never make up information."""
                # Why this prompt? Prevents hallucination
                # Forces AI to only use retrieved chunks
            },
            {
                "role": "user",
                "content": f"""Context from documents:
{context}

Question: {question}

Answer based only on the context above:"""
            }
        ],
        max_tokens=500
    )
    
    return {
        "answer": response.choices[0].message.content,
        "sources": sources,
        "chunks_used": len(chunks)
    }


# ── Chat route ──
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question", "").strip()
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    # Run the RAG pipeline
    question_embedding = embed_question(question)
    chunks = retrieve_chunks(question_embedding)
    
    if not chunks:
        return jsonify({
            "answer": "No documents found. Please ingest some documents first.",
            "sources": [],
            "chunks_used": 0
        })
    
    result = generate_answer(question, chunks)
    return jsonify(result)


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
