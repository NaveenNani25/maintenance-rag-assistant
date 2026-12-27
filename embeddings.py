
from sentence_transformers import SentenceTransformer
from document_loader import load_documents
from chunking import split_documents


# Pre-trained embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def generate_embeddings(chunks):
    """Convert text chunks into numerical vectors."""

    if not chunks:
        raise ValueError("No text chunks available for embedding.")

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # Extract text from each chunk
    texts = [chunk.page_content for chunk in chunks]

    print("Generating embeddings...")

    # Convert texts into numerical vectors
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return model, embeddings


if __name__ == "__main__":

    # Step 1: Load documents
    documents = load_documents()

    # Step 2: Split documents
    chunks = split_documents(documents)

    print("\nTotal chunks:", len(chunks))

    # Step 3: Generate embeddings
    model, embeddings = generate_embeddings(chunks)

    # Step 4: Display embedding information
    print("\n========== EMBEDDING RESULTS ==========")

    print("Total chunks:", len(chunks))
    print("Embedding matrix shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])

    # Display first chunk's embedding
    print("\nFirst chunk source:", chunks[0].metadata["source"])
    print("First chunk text:", chunks[0].page_content[:100])

    print("\nFirst 5 embedding values:")
    print(embeddings[0][:5])

    print("\nEmbeddings generated successfully!")
