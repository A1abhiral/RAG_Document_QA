"""
RAG Document QA System — Main Entry Point
==========================================
This is the main script that orchestrates the entire RAG pipeline.

Two modes of operation:
1. INGEST MODE (--ingest --file <path>):
   Loads a document, chunks it, embeds it, and stores in Pinecone.
   Run this once for each document you want to add to the knowledge base.

2. QUERY MODE (default):
   Connects to the existing Pinecone index and starts an interactive
   Q&A session where you can ask questions about your documents.

Setup:
------
1. Create a .env file in this directory with:
       PINECONE_API_KEY=your_pinecone_api_key_here
       HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here

2. Install dependencies:
       pip install -r requirements.txt

3. Ingest your first document:
       python main.py --ingest --file your_document.pdf

4. Start asking questions:
       python main.py

Architecture:
-------------
    main.py (this file)
        ├── document_loader.py   → Load & chunk documents
        ├── vector_store.py      → Pinecone embedding storage
        └── rag_chain.py         → HuggingFace LLM + retrieval pipeline
"""

import argparse
from document_loader import load_documents, chunk_documents
from vector_store import create_vector_store, load_vector_store
from rag_chain import create_rag_chain


def ingest_document(file_path: str):
    """
    Run the document ingestion pipeline.

    This function processes a document through three stages:
    1. LOAD: Read the document file (PDF or TXT)
    2. CHUNK: Split into smaller overlapping pieces
    3. STORE: Embed and upload to Pinecone vector database

    After ingestion, the document is searchable via the Q&A mode.
    You can ingest multiple documents — they all go into the same index.

    Args:
        file_path (str): Path to the document file to ingest.
    """
    print("=" * 60)
    print("       DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    # ── Stage 1: Load the Document ──────────────────────────────
    print("\n📄 Stage 1: Loading document...")
    print(f"   File: {file_path}")
    documents = load_documents(file_path)
    print(f"   Result: {len(documents)} document section(s) loaded")

    # ── Stage 2: Chunk the Document ─────────────────────────────
    print("\n✂️  Stage 2: Chunking document...")
    # chunk_size=500: Each chunk has at most 500 characters
    # chunk_overlap=50: 50 characters of overlap between adjacent chunks
    chunks = chunk_documents(documents, chunk_size=500, chunk_overlap=50)
    print(f"   Result: {len(chunks)} chunks created")

    # ── Stage 3: Embed & Store in Pinecone ──────────────────────
    print("\n📦 Stage 3: Embedding & storing in Pinecone...")
    print("   This may take a minute for large documents...")
    vectorstore = create_vector_store(chunks)

    # ── Summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("   ✅ INGESTION COMPLETE!")
    print(f"   📊 {len(chunks)} chunks stored in Pinecone")
    print(f"   💡 Run 'python main.py' to start asking questions")
    print("=" * 60)

    return vectorstore


def query_mode():
    """
    Start the interactive Question & Answer mode.

    This function:
    1. Connects to the existing Pinecone vector store
    2. Creates the RAG pipeline (retriever + LLM)
    3. Enters an interactive loop where the user types questions
    4. For each question: retrieves relevant context, generates an answer,
       and displays source documents

    The loop continues until the user types 'exit', 'quit', or 'q'.
    """
    print("=" * 60)
    print("       📚 RAG DOCUMENT QA SYSTEM")
    print("       Powered by Pinecone + HuggingFace")
    print("=" * 60)

    # Connect to the existing Pinecone vector store
    # This doesn't re-upload any data — just establishes a connection
    print("\n🔗 Connecting to Pinecone...")
    vectorstore = load_vector_store()

    # Create the RAG chain (retriever + prompt + LLM)
    print("🤖 Initializing HuggingFace LLM...")
    qa_chain = create_rag_chain(vectorstore)

    print("\n✅ Ready! Ask questions about your ingested documents.")
    print("   Type 'exit' to quit.\n")
    print("-" * 60)

    # ── Interactive Q&A Loop ────────────────────────────────────
    while True:
        # Get the user's question
        question = input("\n❓ Ask: ").strip()

        # Check for exit commands
        if question.lower() in ("exit", "quit", "q"):
            print("\n👋 Goodbye! Thanks for using the RAG QA System.")
            break

        # Skip empty input
        if not question:
            print("   ⚠️  Please enter a question.")
            continue

        # Execute the RAG pipeline
        print("\n🔍 Searching documents & generating answer...")

        try:
            result = qa_chain(question)

            # ── Display the Answer ──────────────────────────────
            print(f"\n💡 Answer:")
            print(f"   {result['answer']}")

            # ── Display Source Documents ────────────────────────
            sources = result["source_documents"]
            print(f"\n📌 Sources ({len(sources)} relevant chunks found):")

            for i, doc in enumerate(sources, 1):
                # Extract metadata for source attribution
                source_file = doc.metadata.get("source", "Unknown")
                page_num = doc.metadata.get("page", "N/A")

                # Show a preview of each source chunk (first 120 characters)
                preview = doc.page_content[:120].replace("\n", " ").strip()

                print(f"   [{i}] Page {page_num} | {preview}...")

        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Please check your API keys and internet connection.")

        print("\n" + "-" * 60)


# =================================================================
# Entry Point
# =================================================================
# This block runs when you execute: python main.py
# It uses argparse to handle command-line arguments:
#   python main.py --ingest --file doc.pdf   → Ingest mode
#   python main.py                           → Query mode (default)

if __name__ == "__main__":
    # Create the argument parser
    parser = argparse.ArgumentParser(
        description="RAG Document QA System — Ask questions about your documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Ingest a document:    python main.py --ingest --file report.pdf
  Ask questions:        python main.py
        """
    )

    # --ingest flag: Switches to ingestion mode
    parser.add_argument(
        "--ingest",
        action="store_true",  # Just a flag, no value needed
        help="Ingest a document into the Pinecone vector store"
    )

    # --file argument: Path to the document (required with --ingest)
    parser.add_argument(
    "--file",
    type=str,
    help="Path to the document file (PDF or TXT). Used with --ingest."
)

    # Parse the command-line arguments
    args = parser.parse_args()

    # Route to the appropriate mode
    if args.ingest:
        # Ingestion mode — need a file path
        if not args.file:
            print("❌ Error: --ingest requires --file argument")
            print("   Usage: python main.py --ingest --file your_document.pdf")
        else:
            ingest_document(args.file)
    else:
        # Default: Query mode
        query_mode()
