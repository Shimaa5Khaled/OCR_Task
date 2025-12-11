

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from pymongo import MongoClient
import tempfile
import uuid
import os
import re
from pdf2image import convert_from_path
import pytesseract

def clean_response(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

# -----------------------------
# MongoDB
# -----------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["pdf_database"]
collection = db["pdf_files"]

# -----------------------------
# LLM + Embeddings
# -----------------------------
llm = ChatOllama(
    model="OxW/Qwen3-0.6B-GGUF",
    temperature=0,
    system="Provide only the final answer. Do not reveal chain-of-thought, reasoning steps, or internal analysis."
)

embedding_model = OllamaEmbeddings(model="granite-embedding")

st.title(" PDF Inteligence System ")

uploaded_file = st.file_uploader("Load PDF", type=["pdf"])

if uploaded_file:

    # ---- 1) Save File ----
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        file_path = temp_file.name

    # ---- 2) Load PDF text ----
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    pdf_text = "\n".join([doc.page_content for doc in documents])
    st.write(f"Number of pages: {len(documents)}")

    # ---- 3) OCR text ----
# ---- 3) OCR text ----
    def ocr_pdf(file_path: str) -> str:
        text = ""
        images = convert_from_path(file_path)
        for i, img in enumerate(images):
            page_text = pytesseract.image_to_string(img)
            text += f"--- Page {i+1} ---\n{page_text}\n"
        return text

    ocr_text = ocr_pdf(file_path)

    st.subheader("🔍OCR Full Text")
    # st.text_area("Full OCR Text", ocr_text, height=300)


    # ---- 4) Merge PDF text + OCR text ----
    full_text = pdf_text + "\n" + ocr_text

    # ---- 5) MongoDB Save ----
    pdf_id = str(uuid.uuid4())
    pdf_data = {
        "id": pdf_id,
        "name": uploaded_file.name,
        "size": uploaded_file.size,
        "text": full_text,
        "path": file_path
    }
    collection.insert_one(pdf_data)

    st.json(pdf_data)

    # ---- 6) Split Text ----
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(full_text)
    chroma_store = Chroma.from_texts(texts=chunks, embedding=embedding_model)

    # ---- 7) Summarization ----
    summary_prompt = f"""
Summarize the following text in 12–15 lines in clear English, covering all important concepts:

{full_text}
"""
    summary_raw = llm.invoke(summary_prompt)
    summary_text = getattr(summary_raw, "content", str(summary_raw))
    summary = clean_response(summary_text)

    st.subheader("Summarization")
    st.write(summary)

    # ---- 8) Classification ----
    classify_prompt = f"""
Classify the PDF content into ONE category only:
- Invoice
- Contract
- Report
- Scientific Paper
- Book
- Resume
- Other

Content:
{full_text}
"""
    classification_raw = llm.invoke(classify_prompt)
    classification_text = getattr(classification_raw, "content", str(classification_raw))
    classification = clean_response(classification_text)

    st.subheader("Classification")
    st.write(classification)

    # ---- 9) Chat with PDF ----
    st.subheader("Chat with your PDF")
    user_question = st.text_input("Ask a question about the PDF:")

    if user_question:
        docs = chroma_store.similarity_search(user_question, k=3)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = f"""
Context:
{context}

Question:
{user_question}

Answer based ONLY on the provided context.
"""
        answer_raw = llm.invoke(prompt)
        answer_text = getattr(answer_raw, "content", str(answer_raw))
        answer = clean_response(answer_text)
        st.write("Answer:")
        st.write(answer)
