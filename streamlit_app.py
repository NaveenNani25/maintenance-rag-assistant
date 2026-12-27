
import streamlit as st

from retriever import get_vector_store
from vector_store import create_vector_store
from llm_handler import generate_answer
from main import save_retrieval_log


# Page configuration
st.set_page_config(
    page_title="Maintenance RAG Assistant",
    page_icon="🏭",
    layout="wide"
)


# Initialize the vector database
@st.cache_resource
def initialize_database():

    try:
        return get_vector_store()

    except (FileNotFoundError, ValueError):
        store, chunks = create_vector_store()
        return store


# Application heading
st.title("🏭 Maintenance RAG Assistant")

st.subheader(
    "AI-Powered Industrial Maintenance Assistant"
)

st.write(
    "Ask questions about industrial equipment, "
    "machine safety, conveyor belts and troubleshooting."
)

st.divider()


# Initialize knowledge base
try:

    vector_store = initialize_database()

    st.success("Maintenance Knowledge Base Connected!")

except Exception as error:

    st.error(f"Database initialization failed: {error}")
    st.stop()


# User input
question = st.text_input(
    "Enter your maintenance question",
    placeholder="Why is my conveyor belt vibrating?"
)


# Submit question
if st.button("Ask AI Assistant", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Searching maintenance documents..."):

                results = vector_store.similarity_search_with_score(
                    question,
                    k=3
                )

            with st.spinner("Generating AI response..."):

                answer = generate_answer(question, results)

            # Display generated answer
            st.divider()

            st.subheader("🤖 AI Generated Answer")

            st.write(answer)

            # Display retrieved chunks
            st.subheader("📚 Retrieved Documents")

            for index, (document, distance) in enumerate(
                results, start=1
            ):

                source = document.metadata.get(
                    "source", "Unknown"
                )

                with st.expander(
                    f"Chunk {index} - {source}"
                ):

                    st.write(document.page_content)

                    st.caption(
                        f"Distance: {float(distance):.4f}"
                    )

            # Save retrieval logs
            try:

                save_retrieval_log(
                    question,
                    results,
                    answer
                )

                st.success("Retrieval log saved successfully!")

            except Exception as log_error:

                st.warning(
                    f"Answer generated, but logging failed: {log_error}"
                )

        except Exception as error:

            st.error(f"Application error: {error}")


st.divider()

st.caption(
    "Powered by Python | LangChain | ChromaDB | OpenAI"
)
