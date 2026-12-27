
from pathlib import Path
from langchain_core.documents import Document


# Get the project directory
BASE_DIR = Path(__file__).resolve().parent

# Documents folder location
DOCUMENTS_DIR = BASE_DIR / "documents"


def load_documents():
    """Load all TXT files from the documents folder."""

    loaded_documents = []

    # Find all text files
    txt_files = list(DOCUMENTS_DIR.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"No TXT files found in {DOCUMENTS_DIR}"
        )

    for file_path in txt_files:

        # Read file content
        text = file_path.read_text(encoding="utf-8")

        if not text.strip():
            print(f"Skipping empty file: {file_path.name}")
            continue

        # Create LangChain Document object
        document = Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path)
            }
        )

        loaded_documents.append(document)

        print(f"Loaded: {file_path.name}")

    return loaded_documents


if __name__ == "__main__":

    documents = load_documents()

    print("\n========== DOCUMENT LOADING RESULT ==========")

    print("Total documents loaded:", len(documents))

    for index, document in enumerate(documents, start=1):
        print(f"\nDocument {index}")
        print("Source:", document.metadata["source"])
        print("Content length:", len(document.page_content))
        print("Content preview:")
        print(document.page_content[:200])
