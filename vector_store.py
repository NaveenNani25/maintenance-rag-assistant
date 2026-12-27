
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from document_loader import load_documents
from chunking import split_documents


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# ChromaDB storage directory
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# ChromaDB collection name
COLLECTION_NAME = "maintenance_documents"

# Same embedding model used in Step 5
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def create_vector_store():
    """Load, chunk, embed and store documents in ChromaDB."""

    # Create vector database folder if it does not exist
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load documents
    print("\nLoading maintenance documents...")
    documents = load_documents()

    # Step 2: Split documents into chunks
    print("\nSplitting documents into chunks...")
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No chunks available for storage.")

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    # Step 3: Initialize embedding model
    print("\nLoading embedding model...")

    embedding_model = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Step 4: Initialize ChromaDB
    print("\nConnecting to ChromaDB...")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(VECTOR_DB_DIR)
    )

    # Step 5: Generate stable IDs for chunks
    ids = [
        f"{chunk.metadata['source']}_chunk_{chunk.metadata['chunk_id']}"
        for chunk in chunks
    ]

    # Step 6: Store chunks and their embeddings
    print("\nStoring embeddings in ChromaDB...")

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return vector_store, chunks


if __name__ == "__main__":

    # Create and populate vector database
    vector_store, chunks = create_vector_store()

    # Verify stored records
    stored_data = vector_store.get(
        include=["metadatas", "documents"]
    )

    print("\n========== CHROMADB RESULTS ==========")

    print("Total chunks prepared:", len(chunks))
    print("Total records stored:", len(stored_data["ids"]))

    print("\nStored document sources:")

    sources = sorted({
        metadata["source"]
        for metadata in stored_data["metadatas"]
    })

    for source in sources:
        print("-", source)

    print("\nVector database location:")
    print(VECTOR_DB_DIR)

    print("\nChromaDB storage completed successfully!")
