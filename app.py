import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(
    page_title="Multi-Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Document RAG Research Assistant")
st.write("Upload PDFs, store them in ChromaDB, and ask questions using RAG.")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

chroma_client = chromadb.PersistentClient(path="./vectorstore")
collection = chroma_client.get_or_create_collection(name="pdf_documents")

client = genai.Client(api_key=GOOGLE_API_KEY)


def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages_data = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages_data.append({
                "filename": uploaded_file.name,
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


def store_chunks_in_chromadb(chunks):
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
        return f"""
Gemini API error occurred.

Possible reasons:
1. Gemini quota exhausted
2. Free tier not active
3. API key or billing issue

Error:
{str(e)}
"""


uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} PDF file(s) uploaded successfully!")

    all_pages_data = []

    for uploaded_file in uploaded_files:
        pages_data = extract_text_from_pdf(uploaded_file)
        all_pages_data.extend(pages_data)

        st.write(f"📄 {uploaded_file.name} - {len(pages_data)} page(s) extracted")

    chunks = split_text_into_chunks(all_pages_data)

    st.write(f"Total chunks created: {len(chunks)}")

    if st.button("Store in Vector Database"):
        with st.spinner("Generating embeddings and storing in ChromaDB..."):
            store_chunks_in_chromadb(chunks)

        st.success("Documents stored successfully in ChromaDB!")


question = st.text_input("Ask a question from your uploaded PDFs")

if question:
    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=2
    )

    retrieved_chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = "\n\n".join(retrieved_chunks)

    with st.spinner("Generating answer using Gemini..."):
        answer = generate_answer(question, context)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    for meta in metadatas:
        st.write(f'📌 {meta["filename"]} - Page {meta["page"]}')

    st.subheader("Retrieved Context")
    for i, chunk in enumerate(retrieved_chunks, start=1):
        with st.expander(f"Context Chunk {i}"):
            st.write(chunk)