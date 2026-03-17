import hashlib
import io
import re
from typing import List

import chromadb
import streamlit as st
from pypdf import PdfReader


CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_chunks"


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_pdf(file_bytes: bytes) -> List[dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = clean_text(text)
        if text:
            pages.append(
                {
                    "page_number": i + 1,
                    "text": text,
                }
            )

    return pages


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def make_doc_id(file_hash: str, page_number: int, chunk_index: int) -> str:
    return f"{file_hash}_p{page_number}_c{chunk_index}"


def add_pdf_to_chroma(uploaded_file):
    collection = get_collection()

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()
    filename = uploaded_file.name

    pages = extract_text_from_pdf(file_bytes)

    if not pages:
        return 0, "No extractable text found. This PDF may be scanned or image-based."

    ids = []
    documents = []
    metadatas = []

    for page in pages:
        page_number = page["page_number"]
        page_text = page["text"]
        chunks = chunk_text(page_text)

        for chunk_index, chunk in enumerate(chunks):
            ids.append(make_doc_id(file_hash, page_number, chunk_index))
            documents.append(chunk)
            metadatas.append(
                {
                    "filename": filename,
                    "file_hash": file_hash,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                }
            )

    # Upsert behavior: delete old chunks for same file hash first
    existing = collection.get(where={"file_hash": file_hash})
    if existing and existing.get("ids"):
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    return len(documents), None


def search_chroma(query: str, n_results: int = 5):
    collection = get_collection()
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
    )
    return results


st.set_page_config(page_title="PDF → Chroma", page_icon="📄")
st.title("PDF meaning extractor → local ChromaDB")

tab1, tab2 = st.tabs(["Upload PDF", "Search"])

with tab1:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        st.write("**Filename:**", uploaded_file.name)
        st.write("**Size:**", f"{uploaded_file.size / 1024:.2f} KB")

        if st.button("Extract and save to Chroma"):
            with st.spinner("Reading PDF, chunking text, and storing embeddings..."):
                count, error = add_pdf_to_chroma(uploaded_file)

            if error:
                st.error(error)
            else:
                st.success(f"Saved {count} chunks to local ChromaDB at `{CHROMA_PATH}`")

with tab2:
    query = st.text_input("Ask a question about your uploaded PDFs")

    if st.button("Search") and query.strip():
        with st.spinner("Searching..."):
            results = search_chroma(query)

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else []

        if not docs:
            st.warning("No results found.")
        else:
            for i, doc in enumerate(docs):
                meta = metas[i] if i < len(metas) else {}
                distance = distances[i] if i < len(distances) else None

                st.markdown(f"### Result {i + 1}")
                st.write(f"**File:** {meta.get('filename', 'Unknown')}")
                st.write(f"**Page:** {meta.get('page_number', '?')}")
                if distance is not None:
                    st.write(f"**Distance:** {distance}")
                st.write(doc)
                st.divider()