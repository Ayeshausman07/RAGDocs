# 🤖 AU RAG Engine  
### *Enterprise-Grade Document Intelligence powered by RAG, Vector Search & LLMs*

<p align="center">
  Intelligent PDF Conversations • Semantic Retrieval • Context-Aware Generation
</p>

---

## 🎯 Overview

**AU RAG Engine** is an advanced AI-powered document intelligence platform designed to transform static PDF files into interactive knowledge systems.

Built using **Retrieval-Augmented Generation (RAG)**, semantic vector search, and **LLaMA 3.3 70B via Groq Cloud**, the platform enables users to upload documents, ask natural language questions, and receive highly accurate, context-aware answers grounded in their own data.

### Key Objectives

✅ Eliminate manual document searching  
✅ Enable conversational document analysis  
✅ Provide transparent, source-grounded answers  
✅ Deliver production-ready AI document intelligence  

---

## 📸 Application Preview

<p align="center">
  <img src="src/images/01.png" width="45%">
  <img src="src/images/02.png" width="45%">
</p>

<p align="center">
  <img src="src/images/03.png" width="45%">
  <img src="src/images/04.png" width="45%">
</p>

<p align="center">
  <img src="src/images/05.png" width="45%">
</p>

---

# ✨ Features

## 📄 Document Intelligence

- PDF upload and parsing
- Automatic document indexing
- Real-time document statistics
- Chunk-based document segmentation
- Source chunk visualization

## 🧠 AI Capabilities

- Retrieval-Augmented Generation (RAG)
- Semantic vector similarity search
- Context-aware response generation
- Groq-powered inference
- LLaMA 3.3 70B integration

## 💬 User Experience

- Interactive conversational interface
- Session-based chat history
- Markdown chat export
- Smart starter prompts
- Responsive sidebar navigation

## ⚡ Performance

- FAISS vector retrieval
- Optimized chunk searching
- Low-latency inference
- Efficient memory management

---

# 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | Streamlit |
| **LLM Provider** | Groq Cloud |
| **Language Model** | LLaMA 3.3 70B |
| **Embeddings** | HuggingFace Sentence Transformers |
| **Vector Database** | FAISS |
| **Document Parsing** | PyPDF + LangChain |
| **Text Processing** | LangChain Splitters |
| **Memory** | ConversationBufferMemory |
| **Backend** | Python 3.11 |

---

# 🏗 System Architecture

```text
User Interface (Streamlit)
        │
        ▼
Document Upload & Parsing
        │
        ▼
Text Chunking Engine
        │
        ▼
Embedding Generation
(sentence-transformers)
        │
        ▼
FAISS Vector Database
        │
        ▼
Semantic Retrieval
(Top-K Similar Chunks)
        │
        ▼
Groq API + LLaMA 3.3 70B
        │
        ▼
Context-Aware Response
```

---

# 🔄 End-to-End Workflow

```text
PDF Upload
   ↓
Document Parsing
   ↓
Text Chunking
   ↓
Embedding Creation
   ↓
FAISS Vector Storage
   ↓
User Query
   ↓
Semantic Retrieval
   ↓
Groq + LLaMA
   ↓
Final Answer
```

---

# 📁 Project Structure

```text
AU-RAG-Engine/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── src/
│   │
│   ├── .env
│   │
│   └── images/
│       ├── 01.png
│       ├── 02.png
│       ├── 03.png
│       ├── 04.png
│       └── 05.png
│
└── venv/
```

---

# ⚙ Installation

## 1 Clone Repository

```bash
git clone <your-repository-url>
cd AU-RAG-Engine
```

## 2 Create Virtual Environment

```bash
py -3.11 -m venv venv
```

## 3 Activate Environment

### Windows

```bash
venv\Scripts\activate
```

## 4 Install Dependencies

```bash
pip install -r requirements.txt
```

## 5 Configure Environment Variables

Create:

```text
src/.env
```

Add:

```env
GROQ_API_KEY=your_groq_api_key
```

## 6 Run Application

```bash
streamlit run app.py
```

---

# 🔐 Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Groq API authentication key |

---

# 🚀 Future Enhancements

- Multi-PDF support
- OCR for scanned documents
- Voice-based document interaction
- Cloud vector storage
- Multi-language support
- Authentication system

---

# 👩‍💻 Author

## Ayesha Usman

**BSCS Student • MERN Stack Developer • AI/ML Engineer**

Passionate about building intelligent, scalable, and human-centered AI applications.

---

# ⭐ Support

If you found this project helpful:

⭐ Star this repository  
🍴 Fork it  
💡 Share feedback