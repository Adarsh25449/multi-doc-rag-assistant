# Multi-Document RAG Research Assistant

A production-style AI research assistant that allows users to upload PDF documents and ask questions using Retrieval-Augmented Generation (RAG).

## Features

- PDF upload and indexing
- PDF text extraction using PyPDF
- Text chunking using LangChain
- Embedding generation using Sentence Transformers
- Vector storage and semantic search using ChromaDB
- FastAPI backend with `/upload` and `/ask` APIs
- Streamlit frontend
- Gemini API integration for answer generation
- Source citation with filename and page number
- Dockerized frontend and backend using Docker Compose

## Tech Stack

Python, FastAPI, Streamlit, LangChain, ChromaDB, Sentence Transformers, PyPDF, Gemini API, Docker

## Project Structure

```text
backend/
  main.py
  rag_pipeline.py

frontend/
  app.py

Dockerfile
docker-compose.yml
requirements.txt
.env.example