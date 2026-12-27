
from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_documents


def split_documents(documents):
    """Split loaded documents into smaller text chunks."""

    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    # Split documents
    chunks = text_splitter.split_documents(documents)

    # Add chunk metadata
    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = index
        chunk.metadata["chunk_length"] = len(chunk.page_content)

    return chunks


if __name__ == "__main__":

    # Load original documents
    documents = load_documents()

    print("Total original documents:", len(documents))

    # Generate chunks
    chunks = split_documents(documents)

    print("\n========== CHUNKING RESULTS ==========")
    print("Total chunks generated:", len(chunks))

    # Display each chunk
    for chunk in chunks:

        print("\n----------------------------------")
        print("Chunk ID:", chunk.metadata["chunk_id"])
        print("Source:", chunk.metadata["source"])
        print("Chunk Length:", chunk.metadata["chunk_length"])
        print("Chunk Content:")
        print(chunk.page_content)

