# 🔧 Maintenance RAG Assistant

### Retrieval-Augmented Generation (RAG) | OpsFlo AI Developer Intern Assignment – Task 4

An AI-powered industrial maintenance assistant that uses Retrieval-Augmented Generation (RAG) to answer maintenance-related questions using a document-based knowledge base.

The application combines **LangChain, Sentence Transformers, ChromaDB and OpenAI LLM** to retrieve relevant maintenance information and generate context-grounded responses.

---

## 📌 Project Overview

The Maintenance RAG Assistant helps users find answers to industrial maintenance questions by searching maintenance manuals, equipment safety instructions and troubleshooting guides.

Instead of sending entire documents to an LLM, the application splits documents into smaller chunks, generates embeddings, stores them in a vector database and retrieves relevant information based on user queries.

The retrieved information is then passed to an LLM to generate a meaningful response.

### Key Objectives

- Load maintenance-related documents.
- Implement document chunking.
- Generate numerical embeddings.
- Store embeddings in a vector database.
- Retrieve relevant document chunks using similarity search.
- Generate answers using retrieved context.
- Display retrieved chunks and source documents.
- Maintain retrieval logs.

---

## 🏗️ System Architecture

The application consists of two major pipelines.

### 1. Document Ingestion Pipeline

```text
Maintenance Documents
        |
        v
Document Loader
        |
        v
Text Chunking
        |
        v
Embedding Generation
        |
        v
ChromaDB Vector Database
```

### 2. Question Answering Pipeline

```text
User Question
      |
      v
Query Embedding
      |
      v
Similarity Search
      |
      v
Retrieve Top-K Chunks
      |
      v
Context Construction
      |
      v
OpenAI LLM
      |
      v
Final AI Answer
      |
      v
Retrieval Logging
```

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| RAG Framework | LangChain |
| Document Splitting | RecursiveCharacterTextSplitter |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Framework | Sentence Transformers |
| Vector Database | ChromaDB |
| LLM | OpenAI API |
| LLM Integration | ChatOpenAI |
| Environment Management | python-dotenv |
| Logging | JSON |
| IDE | Visual Studio Code |
| Version Control | Git and GitHub |

---

## 📂 Project Structure

```text
maintenance-rag-assistant/
│
├── documents/
│   ├── maintenance_manual.txt
│   ├── machine_safety.txt
│   └── troubleshooting.txt
│
├── vector_db/
│   └── ChromaDB persistent storage
│
├── logs/
│   └── retrieval_logs.json
│
├── documentation/
│   ├── architecture.md
│   ├── assumptions.md
│   ├── production_improvements.md
│   └── tradeoffs.md
│
├── sample_inputs/
│   └── test_cases.md
│
├── sample_outputs/
│   └── sample_run.md
│
├── main.py
├── document_loader.py
├── chunking.py
├── embeddings.py
├── vector_store.py
├── retriever.py
├── llm_handler.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or above.
- Visual Studio Code.
- Git.
- OpenAI API account with available API credits.
- Internet connection for model downloads and API requests.

### Step 1: Clone the Repository

```bash
git clone https://github.com/NaveenNani25/maintenance-rag-assistant.git
```

Navigate to the project directory:

```bash
cd maintenance-rag-assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root directory.

```text
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_supported_model_name
```

Replace the placeholders with your actual API credentials and configured model.

**Important:** Never upload your actual `.env` file or API key to GitHub.

---

## 🚀 Running the Application

Execute the following commands from the project directory.

### Step 1: Load Documents

```bash
python document_loader.py
```

Reads all maintenance-related text documents from the documents folder.

### Step 2: Perform Document Chunking

```bash
python chunking.py
```

Splits the loaded documents into smaller text chunks.

Configuration:

- Chunk size: 500 characters.
- Chunk overlap: 50 characters.

### Step 3: Generate Embeddings

```bash
python embeddings.py
```

Uses the Sentence Transformer model `all-MiniLM-L6-v2` to generate 384-dimensional numerical vectors.

### Step 4: Store Embeddings in ChromaDB

```bash
python vector_store.py
```

Stores document chunks, embeddings and associated metadata in persistent ChromaDB storage.

### Step 5: Test Document Retrieval

```bash
python retriever.py
```

Performs similarity search and retrieves the top three relevant document chunks.

### Step 6: Run the Complete RAG Application

```bash
python main.py
```

The application accepts maintenance-related questions interactively.

Enter `exit` to close the application.

---

## 💬 Sample Questions

The assistant supports questions such as:

1. How do I inspect a conveyor belt?
2. Why is my conveyor belt vibrating?
3. What causes unusual machine noise?
4. What should I do before repairing a machine?
5. Who should perform electrical repairs?
6. What are the possible causes of motor overheating?
7. Why is my machine not starting?
8. Why is my conveyor belt slipping?
9. What is the recommended procedure for sensor calibration?
10. Who invented the telephone?

---

## 📊 Sample Execution

### User Question

```text
Why is my conveyor belt vibrating?
```

### Retrieved Information

Example relevant information:

```text
Source: troubleshooting.txt

Possible Causes:
- Incorrect belt tension.
- Misaligned conveyor rollers.
- Worn moving components.
```

### Generated Answer

```text
The conveyor belt may be vibrating due to
incorrect belt tension or misaligned rollers.

Recommended actions:

1. Inspect belt tension.
2. Check roller alignment.
3. Inspect moving components for wear or damage.
```

*The above is an illustrative example. Actual retrieval results and model responses depend on the documents and application execution.*

---

## 🧪 Testing and Evaluation

The application includes test scenarios for:

- Conveyor belt inspection.
- Conveyor belt vibration.
- Unusual machine noise.
- Equipment safety.
- Electrical maintenance.
- Motor overheating.
- Machine starting problems.
- Unsupported questions.

### Unsupported Question Handling

The application uses a grounding prompt that instructs the LLM to answer only from retrieved context.

For questions that cannot be supported by the available maintenance documents, the expected response is:

```text
The available maintenance documents do not
provide sufficient information to answer
this question.
```

This behaviour should be verified during testing because prompt instructions alone cannot guarantee that an LLM will always reject unsupported answers.

---

## 📝 Retrieval Logging

The application includes functionality to record retrieval activity in:

```text
logs/retrieval_logs.json
```

The log structure includes:

- Timestamp.
- User query.
- Retrieved document chunks.
- Source filenames.
- Chunk identifiers.
- Similarity distances.
- Generated answers.

The log file is created when the application successfully completes a question and executes its logging function.

---

## 🔍 Important Configuration Details

### Embedding Model

`all-MiniLM-L6-v2`

- Converts document chunks into numerical vectors.
- Produces 384-dimensional embeddings.
- Supports semantic similarity search.

### Chunking Configuration

| Parameter | Value |
|---|---:|
| Chunk Size | 500 |
| Chunk Overlap | 50 |

### Retrieval Configuration

| Parameter | Value |
|---|---:|
| Vector Database | ChromaDB |
| Retrieval Method | Similarity Search |
| Top-K | 3 |

---

## ⚠️ Limitations

- The knowledge base contains a limited number of maintenance documents.
- Retrieval quality depends on document quality and chunking configuration.
- The application requires an active OpenAI API connection and available credits.
- Similarity search may return irrelevant chunks for unrelated questions.
- LLM-generated answers require validation against the original maintenance documents.
- The application does not replace manufacturer-approved procedures or qualified maintenance personnel.

---

## 🔮 Future Improvements

- Support PDF and DOCX document ingestion.
- Implement hybrid search.
- Add reranking models to improve retrieval accuracy.
- Introduce metadata-based filtering.
- Implement answer-grounding evaluation.
- Add document version management.
- Develop an interactive Streamlit or React interface.
- Introduce authentication and document access control.
- Add retrieval-quality and response-latency monitoring.

---

## 📚 Documentation

Additional project documentation is available in the `documentation/` folder.

- `architecture.md` – Technical architecture.
- `assumptions.md` – Project assumptions.
- `tradeoffs.md` – Technology selection and trade-offs.
- `production_improvements.md` – Potential production enhancements.

---

## 👨‍💻 Author

**Naveen Nani**

AI Developer Intern Assignment – Task 4

GitHub Repository:

https://github.com/NaveenNani25/maintenance-rag-assistant

---

## 📄 License

This project was developed for the OpsFlo AI Developer Intern technical assessment and educational purposes.
