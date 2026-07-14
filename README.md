# RAG Notes Q&A

A Retrieval-Augmented Generation (RAG) system that answers questions grounded in your own PDF notes — built from scratch to understand the full RAG pipeline, not just call a library.

## How it works

```
PDF → text extraction → chunking (with overlap) → embeddings → ChromaDB → semantic retrieval → Groq LLM → answer
```

1. **Extract** text from a PDF (`pypdf`)
2. **Chunk** the text into overlapping segments to avoid cutting sentences at chunk boundaries
3. **Embed** each chunk into a 384-dimensional vector using `sentence-transformers` (`all-MiniLM-L6-v2`)
4. **Store** embeddings in a local ChromaDB vector database
5. **Retrieve** the most relevant chunks for a user's question using cosine similarity
6. **Generate** a grounded answer with Groq (`llama-3.3-70b-versatile`), instructed to answer only from retrieved context

## Why this approach

- Chunks overlap by 100 characters so information isn't lost at chunk boundaries
- Retrieval returns top-3 chunks (not just 1) to reduce the risk of missing relevant context
- The LLM prompt explicitly instructs "if the answer isn't in the context, say you don't know" to reduce hallucination

## Setup

```bash
python3 -m venv ragenv
source ragenv/bin/activate   # on Windows: ragenv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key:
```
GROQ_API_KEY=your_key_here
```

## Usage

```bash
python rag_qa.py
```

You'll be prompted for a PDF file path and then a question. The system will extract, chunk, embed, store, retrieve, and answer — all in one run.

## Tech stack

- **Groq API** — LLM generation (`llama-3.3-70b-versatile`)
- **ChromaDB** — local vector database
- **sentence-transformers** — embedding model (`all-MiniLM-L6-v2`)
- **pypdf** — PDF text extraction

## Limitations / next steps

- Fixed-size chunking (character-based) doesn't respect semantic boundaries like paragraphs or sections
- No re-ranking of retrieved chunks
- PDF text extraction struggles with tables/images (text-only extraction)
- Next: LangGraph for stateful multi-step agent orchestration
