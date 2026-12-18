
# 🏢 Invest Telangana Global Summit 2026

## Hybrid RAG Assistant

An AI-powered question-answering application that helps users retrieve information from the Invest Telangana Global Summit 2026 report.

## 🚀 Technologies Used

- Python
- Streamlit
- LangChain
- Google Gemini
- FAISS Vector Database
- BM25
- Reciprocal Rank Fusion (RRF)
- HuggingFace Embeddings
- Sentence Transformers

## ✨ Features

- PDF document ingestion
- Fixed-size text chunking
- Semantic search using FAISS
- Keyword search using BM25
- Hybrid retrieval using RRF
- AI-powered answers using Gemini
- Retrieved sources with page numbers
- Interactive Streamlit interface
- Chat history
- Clear chat option

## 📂 Project Structure

```text
invest_telangan_rag/
│
├── data/
│   └── data.pdf
│
├── app.py
├── ingestion.py
├── retrieval.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/rakshitha070804/Invest-Telangana-Hybrid-RAG.git
```

### 2. Navigate to project folder

```bash
cd Invest-Telangana-Hybrid-RAG
```

### 3. Create virtual environment

```bash
python -m venv .venv
```

### 4. Activate environment

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## 🔑 Environment Variables

Create a `.env` file and add your Gemini API key:

```env
GOOGLE_API_KEY=your_api_key_here
```

Never upload your actual API key to GitHub.

## ▶️ Run the Project

### Step 1: Process the PDF

```bash
python ingestion.py
```

### Step 2: Start Streamlit

```bash
streamlit run app.py
```

## 🔍 How It Works

1. Load the Invest Telangana PDF report.
2. Extract text from the PDF.
3. Split text into fixed-size chunks.
4. Generate embeddings using HuggingFace.
5. Store embeddings in FAISS.
6. Retrieve relevant information using BM25 and FAISS.
7. Combine results using Reciprocal Rank Fusion.
8. Generate answers using Google Gemini.
9. Display answers and retrieved sources in Streamlit.

## 👩‍💻 Author

Rakshitha

Python Full Stack Developer | AI & RAG Enthusiast
