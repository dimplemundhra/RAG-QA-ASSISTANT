# 📚 RAG-Based Intelligent QA Assistant

An end-to-end Generative AI application designed to simplify software requirements analysis, intelligent document question answering and automated test case generation using locally hosted Large Language Models.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?logo=ollama&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## 🎯 Problem Statement

Software testers, developers and business analysts frequently work with lengthy software requirements specifications and technical documentation. Manually searching these documents and preparing test cases can be time-consuming.

This project leverages Retrieval-Augmented Generation (RAG) to retrieve relevant document information and generate context-aware answers and requirement-based test cases.

## ✨ Key Features

- Multi-document upload supporting PDF, DOCX and TXT.
- Automated document extraction and text chunking.
- Local vector embeddings using Nomic Embed Text.
- FAISS-based semantic similarity search.
- Intelligent question answering using Llama 3.2.
- Conversational memory for follow-up questions.
- Document source citations and references.
- Automated positive, negative and boundary-value test case generation.
- Test case export in CSV format.
- Response latency monitoring.
- Basic RAG performance evaluation.
- Local AI inference without paid API dependencies.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Upload Documents] --> B[Document Extraction]
    B --> C[Text Chunking]
    C --> D[Nomic Embedding Model]
    D --> E[FAISS Vector Store]
    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Similarity Search]
    E --> H
    H --> I[Retrieved Context]
    I --> J[Ollama - Llama 3.2]
    F --> J
    J --> K[Context-Aware Answer]
    J --> L[Test Case Generation]
    L --> M[CSV Export]
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Ollama | Local LLM inference |
| Llama 3.2 | Natural language generation |
| Nomic Embed Text | Text embeddings |
| LangChain | RAG orchestration |
| FAISS | Vector similarity search |
| Streamlit | Interactive frontend |
| Pandas | Data processing and CSV export |
| PyPDF | PDF extraction |
| python-docx | Word document extraction |

## 📸 Application Screenshots

### Application Dashboard

![Dashboard](screenshots/homepage.png)

### Intelligent Document Question Answering

![Question Answering](screenshots/question_answering.png)

### Automated Test Case Generation

![Test Case Generation](screenshots/test_case_generation.png)

## 🚀 Installation and Setup

### Prerequisites

- Python 3.11 or 3.12
- Ollama
- Git
- Recommended RAM: 8 GB or higher

### 1. Clone the repository

```bash
git clone https://github.com/dimpplemundhra/RAG-QA-Assistant.git
cd RAG-QA-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Ollama models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 5. Configure environment variables

Copy `.env.example` to `.env`.

```powershell
Copy-Item .env.example .env
```

### 6. Verify the setup

```bash
python check_setup.py
```

### 7. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## 📖 How It Works

1. The user uploads a software requirements document or testing manual.
2. The application extracts and divides the document into overlapping text chunks.
3. Nomic Embed Text converts the chunks into numerical embeddings.
4. FAISS indexes the embeddings for semantic similarity search.
5. Relevant document chunks are retrieved based on the user's question.
6. Llama 3.2 generates an answer using the retrieved context.
7. The application displays the response alongside supporting document references.

## 📊 RAG Evaluation

The project includes an evaluation pipeline to measure:

- Answer pattern match rate
- Retrieval Hit Rate@K
- Average response latency

Run the evaluation using:

```bash
python evaluate.py
```

Evaluation results are exported to a CSV file. Automated pattern matching is supplemented by manual verification of answer correctness and source faithfulness.

## 🔒 Privacy and Cost

The configured language and embedding models run locally through Ollama. Document inference does not require sending document content to a cloud LLM provider.

The application does not require a paid LLM API or API key.

## ⚠️ Limitations

- Response speed depends on available hardware.
- Generated answers and citations require verification.
- Scanned PDFs require additional OCR support.
- The FAISS index is maintained in memory during the application session.
- Generated test cases require human review before practical use.

## 🔮 Future Enhancements

- Hybrid semantic and keyword retrieval
- Cross-encoder reranking
- OCR support
- Requirement traceability matrix
- Document version comparison
- Persistent vector storage
- Advanced RAG evaluation dashboard

## 👩‍💻 Author

**Dimple Mundhra**

Interested in Artificial Intelligence, Machine Learning, Generative AI and intelligent software solutions.