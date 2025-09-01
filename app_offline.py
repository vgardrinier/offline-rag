import warnings
from urllib3.exceptions import NotOpenSSLWarning
warnings.filterwarnings("ignore", category=NotOpenSSLWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*NumPy.*")

import os
import numpy as np
from langchain.chains import RetrievalQA
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.embeddings.base import Embeddings

# Disable internet access for transformers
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
            # Create a deterministic embedding based on text content
            # This is a simple hash-based approach for offline use
            embedding = self._text_to_embedding(text)
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, text):
        """Create deterministic embedding for a query"""
        return self._text_to_embedding(text)
    
    def _text_to_embedding(self, text):
        """Convert text to a deterministic embedding vector"""
        # Simple hash-based embedding for offline use
        # This is not as sophisticated as transformer models but works offline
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

def run_chat():
    # Use local embeddings that don't require internet
    local_embeddings = LocalEmbeddings(dimension=384)
    
    # Load the existing vector store
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=local_embeddings)
    retriever = db.as_retriever()
    
    # Use local LLM
    llm = OllamaLLM(model="mistral")
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    print("🤖 Offline RAG System Ready!")
    print("Ask me anything about your docs (type 'exit' to quit):")
    print("-" * 50)
    
    while True:
        try:
            q = input(">>> ")
            if q.lower() in ["exit", "quit"]:
                break
            if not q.strip():
                continue
                
            print("🔍 Searching...")
            a = qa_chain.invoke(q)
            print("🧠", a)
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again.")

if __name__ == "__main__":
    run_chat() 