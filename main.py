
import json
from datetime import datetime
from pathlib import Path

from retriever import retrieve_relevant_chunks
from llm_handler import generate_answer


# Project paths
BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / "logs" / "retrieval_logs.json"


def display_retrieved_chunks(results):
    """Display retrieved chunks and their source information."""

    print("\n========== RETRIEVED CHUNKS ==========")

    for index, (document, distance) in enumerate(
        results, start=1
    ):

        print("\n--------------------------------------")
        print(f"Chunk: {index}")
        print("Source:", document.metadata.get("source"))
        print("Chunk ID:", document.metadata.get("chunk_id"))
        print("Distance:", round(float(distance), 4))
        print("\nRetrieved Content:")
        print(document.page_content)


def save_retrieval_log(query, results, answer):
    """Save query, retrieved chunks and answer in JSON."""

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Load existing logs
    if LOG_FILE.exists():
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as file:
                logs = json.load(file)

            if not isinstance(logs, list):
                logs = []

        except (json.JSONDecodeError, OSError):
            logs = []
    else:
        logs = []

    # Prepare retrieved chunk information
    retrieved_chunks = []

    for document, distance in results:

        retrieved_chunks.append({
            "source": document.metadata.get("source"),
            "chunk_id": document.metadata.get("chunk_id"),
            "distance": float(distance),
            "content": document.page_content
        })

    # Create log record
    log_record = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "user_query": query,
        "retrieved_chunks": retrieved_chunks,
        "generated_response": answer
    }

    logs.append(log_record)

    # Save logs
    with open(LOG_FILE, "w", encoding="utf-8") as file:
        json.dump(logs, file, indent=4, ensure_ascii=False)

    print("\nRetrieval log saved successfully!")


def run_rag_assistant():
    """Run the complete RAG application."""

    print("\n========================================")
    print("       MAINTENANCE RAG ASSISTANT")
    print("========================================")

    print("\nAsk your industrial maintenance questions.")
    print("Type 'exit' to close the application.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nThank you for using Maintenance RAG Assistant!")
            break

        if not query:
            print("Please enter a valid question.")
            continue

        try:

            # Step 1: Retrieve relevant chunks
            results = retrieve_relevant_chunks(query, k=3)

            if not results:
                print("No relevant chunks were retrieved.")
                continue

            # Step 2: Display retrieved chunks
            display_retrieved_chunks(results)

            # Step 3: Generate LLM response
            print("\n========== GENERATING AI RESPONSE ==========")

            answer = generate_answer(query, results)

            # Step 4: Display final answer
            print("\n========== FINAL AI ANSWER ==========")
            print(answer)

            # Step 5: Save retrieval log
            save_retrieval_log(query, results, answer)

        except Exception as error:

            print("\nAn error occurred while processing your question.")
            print("Error:", error)


if __name__ == "__main__":
    run_rag_assistant()
