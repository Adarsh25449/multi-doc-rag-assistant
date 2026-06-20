import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path="./vectorstore")
collection = chroma_client.get_or_create_collection(name="pdf_documents")


def extract_text_from_pdf(file_path, filename):
    reader = PdfReader(file_path)
    pages_data = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages_data.append({
                "filename": filename,
                "page": page_number,
                "text": text
            })

    return pages_data


def split_text_into_chunks(pages_data):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = []

    for page_data in pages_data:
        split_texts = splitter.split_text(page_data["text"])

        for i, chunk_text in enumerate(split_texts):
            chunks.append({
                "id": f'{page_data["filename"]}_page_{page_data["page"]}_chunk_{i}',
                "text": chunk_text,
                "filename": page_data["filename"],
                "page": page_data["page"]
            })

    return chunks


def store_chunks(chunks):
    for chunk in chunks:
        embedding = embedding_model.encode(chunk["text"]).tolist()

        collection.upsert(
            ids=[chunk["id"]],
            documents=[chunk["text"]],
            embeddings=[embedding],
            metadatas=[{
                "filename": chunk["filename"],
                "page": chunk["page"]
            }]
        )

    return len(chunks)


def retrieve_chunks(question, n_results=2):
    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )

    return results


def generate_answer(question, context):
    prompt = f"""
You are a helpful AI research assistant.

Answer the user's question using only the provided context.
If the answer is not available in the context, say:
"I could not find this information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return response.text

    except Exception as e:
        return f"Gemini API error occurred. Please check API key/quota. Error: {str(e)}"