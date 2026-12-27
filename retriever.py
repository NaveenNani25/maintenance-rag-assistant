
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Persistent ChromaDB location
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Collection name used in Step 6
COLLECTION_NAME = "maintenance_documents"

# Same embedding model used in Steps 5 and 6
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_vector_store():
    """Connect to the existing ChromaDB database."""

    if not VECTOR_DB_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Run vector_store.py first."
        )

    # Initialize the same embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Connect to existing database
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(VECTOR_DB_DIR)
    )

    # Verify database records
    stored_data = vector_store.get(
        include=["metadatas"]
    )

    if not stored_data["ids"]:
        raise ValueError(
            "ChromaDB is empty. Run vector_store.py first."
        )

    return vector_store


def retrieve_relevant_chunks(query, k=3):
    """Retrieve the most relevant chunks for a user query."""

    if not query or not query.strip():
        raise ValueError("Please enter a valid question.")

    vector_store = get_vector_store()

    # Perform similarity search
    results = vector_store.similarity_search_with_score(
        query,
        k=k
    )

    return results


if __name__ == "__main__":

    # Sample user query
    query = "What should I do before repairing a machine?"

    print("\n========== USER QUESTION ==========")
    print(query)

    # Retrieve top 3 relevant chunks
    
    results = retrieve_relevant_chunks(query, k=3)

    print("\n========== RETRIEVED CHUNKS ==========")

    for rank, (document, distance) in enumerate(results, start=1):

        print("\n----------------------------------")
        print("Result:", rank)
        print("Source:", document.metadata.get("source"))
        print("Chunk ID:", document.metadata.get("chunk_id"))
        print("Distance:", round(float(distance), 4))
        print("Retrieved Content:")
        print(document.page_content)

    print("\nRetrieval completed successfully!")
