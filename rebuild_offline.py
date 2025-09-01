import warnings
from urllib3.exceptions import NotOpenSSLWarning
warnings.filterwarnings("ignore", category=NotOpenSSLWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*NumPy.*")

import os
import numpy as np
import shutil
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.embeddings.base import Embeddings

# Disable internet access
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

class LocalEmbeddings(Embeddings):
    """Local embeddings using a simple hash-based approach for offline use"""
    
    def __init__(self, dimension=384):
        self.dimension = dimension
    
    def embed_documents(self, texts):
        """Create deterministic embeddings based on text content"""
        embeddings = []
        for text in texts:
            embedding = self._text_to_embedding(text)
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, text):
        """Create deterministic embedding for a query"""
        return self._text_to_embedding(text)
    
    def _text_to_embedding(self, text):
        """Convert text to a deterministic embedding vector"""
        import hashlib
        
        # Create a hash of the text
        text_hash = hashlib.md5(text.encode()).hexdigest()
        
        # Convert hash to a list of numbers
        numbers = []
        for i in range(0, len(text_hash), 2):
            numbers.append(int(text_hash[i:i+2], 16))
        
        # Pad or truncate to desired dimension
        while len(numbers) < self.dimension:
            numbers.extend(numbers[:self.dimension - len(numbers)])
        
        # Normalize to unit vector
        embedding = np.array(numbers[:self.dimension], dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.tolist()

CHROMA_PATH = "vector_store"
OFFLINE_CHROMA_PATH = "vector_store_offline"
SPLITS_FILE = "splits.txt"

def rebuild_offline_vectorstore():
    """Rebuild the vector store with local embeddings"""
    
    print("🔄 Rebuilding vector store with offline embeddings...")
    
    # Backup existing vector store
    if os.path.exists(CHROMA_PATH):
        backup_path = f"{CHROMA_PATH}_backup"
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.copytree(CHROMA_PATH, backup_path)
        print(f"📦 Backed up existing vector store to {backup_path}")
    
    # Read the splits
    print("📖 Reading document splits...")
    with open(SPLITS_FILE, "r") as f:
        raw = f.read()
    chunks = [c.strip() for c in raw.split("---") if c.strip()]
    docs = [Document(page_content=c) for c in chunks]
    
    print(f"📄 Found {len(docs)} document chunks")
    
    # Create local embeddings
    local_embeddings = LocalEmbeddings(dimension=384)
    
    # Create new vector store with local embeddings
    print("🔧 Creating new vector store with local embeddings...")
    db = Chroma.from_documents(docs, local_embeddings, persist_directory=CHROMA_PATH)
    
    print("✅ Offline vector store created successfully!")
    print(f"📊 Vector store contains {len(docs)} documents")
    print("🚀 You can now run app_offline.py without internet connection!")

if __name__ == "__main__":
    rebuild_offline_vectorstore() 