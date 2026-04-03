  # Med-Buddy (Groq Version) 🏥

A medical document chatbot that lets you upload PDFs and ask questions about them using RAG (Retrieval-Augmented Generation). This version uses Groq's fast inference with local embeddings for efficiency.

## Features
- Upload and query medical PDF documents
- Powered by Groq LLM + LlamaIndex
- Local embeddings (FastEmbed) — no API quota used for embeddings
- Response caching and multi-key API rotation
- TruLens evaluation integration for response quality
- Persistent indexing with crash recovery

## Tech Stack
- Python, Streamlit
- LlamaIndex, Groq API
- FastEmbed for local embeddings
- TruLens for evaluation

## Getting Started

### Prerequisites
- Python 3.9+
- A Groq API key (get one from [Groq Console](https://console.groq.com/))

### Installation
```bash
git clone https://github.com/yourusername/med-buddy.git
cd med-buddy
pip install -r requirements.txt
```

### Setup
Create a `keys.env` file in the project root with your Groq API keys (multiple keys for rotation):
```
GROQ_API_KEYS=[
    "your_first_groq_key_here",
    "your_second_groq_key_here",
    "your_third_groq_key_here"
]
```

### Run
```bash
streamlit run groq.py
```

## Usage
1. Upload a PDF in the sidebar.
2. Ask questions about the document in the chat interface.
3. View TruLens evaluation scores for each response.
4. Manage API keys and monitor usage in the sidebar.

## Notes
- Embeddings run locally (no API calls), saving costs.
- Supports key rotation if quotas are hit.
- Indexes are cached persistently for faster reloads.
