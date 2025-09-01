from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

CHROMA_PATH = "vector_store"
SPLITS_FILE = "splits.txt"

def embed():
    with open(SPLITS_FILE, "r") as f:
        raw = f.read()
    chunks = [c.strip() for c in raw.split("---") if c.strip()]
    docs = [Document(page_content=c) for c in chunks]

    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma.from_documents(docs, embedder, persist_directory=CHROMA_PATH)
    print(f"Embedded {len(docs)} chunks into vector store.")

if __name__ == "__main__":
    embed()
