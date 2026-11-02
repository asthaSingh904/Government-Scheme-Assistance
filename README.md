# Government Scheme Assistance

An AI-powered RAG (Retrieval-Augmented Generation) application that helps users understand Indian government scholarship schemes by asking questions about uploaded PDF guidelines.

## Features

- Upload scholarship guideline PDFs.
- Extract and process PDF text.
- Split documents into smaller chunks.
- Generate semantic embeddings using FastEmbed.
- Retrieve relevant passages using Qdrant.
- Generate answers using Llama 3.2 through Ollama.
- Display source page references with answers.

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- FastEmbed
- multilingual-e5-large
- Qdrant
- Ollama
- Llama 3.2 (3B)

## Project Structure

```text
Government-Scheme-Assistance/
├── app.py
├── convert_pdfs.py
├── clean_text.py
├── chunk_text.py
├── chunk_by_section.py
├── create_embeddings.py
├── search_chunks.py
├── search_qdrant.py
├── setup_qdrant.py
├── requirements.txt
├── README.md
└── .gitignore
```
