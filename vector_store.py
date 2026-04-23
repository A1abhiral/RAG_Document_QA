import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()


def get_embeddings():
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",

        model_kwargs={
            "device": "cpu"  
        },

        encode_kwargs={
            "normalize_embeddings": True  
        },
    )
    return embeddings


def init_pinecone_index(index_name="rag-document-qa"):
   
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError(
            "PINECONE_API_KEY not found. "
            "Set it in your .env file: PINECONE_API_KEY=your_key_here"
        )

    pc = Pinecone(api_key=api_key)

    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing_indexes:
        print(f"[...] Creating Pinecone index '{index_name}'...")

        pc.create_index(
            name=index_name,

            dimension=384,

            metric="cosine",

            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("[...] Waiting for index to be ready...")
        time.sleep(10)  
        print(f"[✓] Index '{index_name}' created successfully")
    else:
        print(f"[✓] Index '{index_name}' already exists")

    return pc.Index(index_name)


def create_vector_store(chunks, index_name="rag-document-qa"):
   
    embeddings = get_embeddings()

    init_pinecone_index(index_name)

    print(f"[...] Embedding and uploading {len(chunks)} chunks to Pinecone...")


    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,      
        embedding=embeddings,  
        index_name=index_name,  
    )

    print(f"[✓] Stored {len(chunks)} chunks in Pinecone index '{index_name}'")
    return vectorstore


def load_vector_store(index_name="rag-document-qa"):
   
    embeddings = get_embeddings()

    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
    )

    print(f"[✓] Connected to existing Pinecone index '{index_name}'")
    return vectorstore
