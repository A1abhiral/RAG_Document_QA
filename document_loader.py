from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
import re


# =========================
# CLEAN TEXT (IMPORTANT FIX)
# =========================
def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)          # remove extra spaces
    text = re.sub(r'\n+', '\n', text)         # normalize new lines
    return text.strip()


def load_documents(file_path: str):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))

    elif path.suffix.lower() == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")

    else:
        raise ValueError("Only PDF and TXT supported")

    documents = loader.load()

    # 🔥 CLEAN DOCUMENTS (IMPORTANT FIX)
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    print(f"[✓] Loaded {len(documents)} documents")
    return documents


# =========================
# IMPROVED CHUNKING
# =========================
def chunk_documents(documents, chunk_size=400, chunk_overlap=80):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,

        # better splitting order for PDFs
        separators=["\n\n", "\n", ".", " ", ""],

        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # 🔥 EXTRA CLEANING ON CHUNKS
    for chunk in chunks:
        chunk.page_content = clean_text(chunk.page_content)

    print(f"[✓] Created {len(chunks)} high-quality chunks")
    return chunks