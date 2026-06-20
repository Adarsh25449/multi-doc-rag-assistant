import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Multi-Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Document RAG Research Assistant")
st.write("Upload PDFs and ask questions using FastAPI + RAG backend.")

uploaded_file = st.file_uploader(
    "Upload a PDF file",
    type=["pdf"]
)

if uploaded_file:
    if st.button("Upload and Index PDF"):
        with st.spinner("Uploading and indexing PDF..."):
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf"
                )
            }

            response = requests.post(
                f"{API_URL}/upload",
                files=files
            )

        if response.status_code == 200:
            result = response.json()
            st.success(result["message"])
            st.write(f"Filename: {result['filename']}")
            st.write(f"Pages extracted: {result['pages_extracted']}")
            st.write(f"Chunks stored: {result['chunks_stored']}")
        else:
            st.error("Upload failed")
            st.write(response.text)

st.divider()

question = st.text_input("Ask a question from your uploaded PDFs")

if question:
    if st.button("Get Answer"):
        with st.spinner("Getting answer from backend..."):
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": question}
            )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Sources")
            for source in result["sources"]:
                st.write(f"📌 {source['filename']} - Page {source['page']}")

            with st.expander("Retrieved Context"):
                for chunk in result["retrieved_context"]:
                    st.write(chunk)
                    st.write("---")
        else:
            st.error("Question answering failed")
            st.write(response.text)