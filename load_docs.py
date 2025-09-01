from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os, glob, shutil

DOCS_DIR = "docs"
SPLITS_FILE = "splits.txt"

def load_and_split():
    loaders = []
    for file in glob.glob(f"{DOCS_DIR}/*.pdf"):
        loaders.append(PyPDFLoader(file))
    for file in glob.glob(f"{DOCS_DIR}/*.txt"):
        loaders.append(TextLoader(file))

    documents = []
    for loader in loaders:
        documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(documents)

    with open(SPLITS_FILE, "w") as f:
        for s in splits:
            f.write(s.page_content + "\n---\n")

    print(f"Loaded and split {len(splits)} chunks.")

if __name__ == "__main__":
    load_and_split()
