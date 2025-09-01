# Offline RAG Starter

This is a minimal Retrieval-Augmented Generation (RAG) stack that works fully offline using:

- 📄 Your local documents (PDFs, TXT)
- 🧠 SentenceTransformers for embeddings
- 🧠 Ollama for local LLM (like mistral)
- 💾 ChromaDB for vector storage

### Setup

1. Drop your docs into `docs/`
2. Run:
```bash
pip install -r requirements.txt
python load_docs.py
python embed.py
python app.py
```

Then ask your documents anything.

This stack works with no internet after setup.
