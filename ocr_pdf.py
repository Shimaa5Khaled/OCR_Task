
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from pymongo import MongoClient
import tempfile, uuid, os, re
from pdf2image import convert_from_path
import pytesseract

app = FastAPI(title="PDF Intelligence System API")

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

def clean_response(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def ocr_pdf(file_path: str) -> str:
    """Convert PDF pages to images and extract text with OCR."""
    text = ""
    images = convert_from_path(file_path)
    for i, img in enumerate(images):
        page_text = pytesseract.image_to_string(img)
        text += f"--- Page {i+1} ---\n{page_text}\n"
    return text

@app.post("/")
async def process_pdf(file: UploadFile = File(...), question: str = Form(None)):
    # 1) Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        contents = await file.read()
        temp_file.write(contents)
        file_path = temp_file.name

    # 2) Load PDF text
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    pdf_text = "\n".join([doc.page_content for doc in documents])

    # 3) OCR text
    ocr_text = ocr_pdf(file_path)
    
    # ==== DEBUG: Print OCR text for testing ====
    print("===== OCR Output =====")

    full_text = pdf_text + "\n" + ocr_text

    # 5) Store in MongoDB
    pdf_id = str(uuid.uuid4())
    pdf_data = {
        "id": pdf_id,
        "name": file.filename,
        "size": len(contents),
        "num_pages": len(documents),
        "text": full_text,
        "path": file_path
    }
    collection.insert_one(pdf_data)

    # 6) Split text + Chroma embeddings
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(full_text)
    chroma_store = Chroma.from_texts(texts=chunks, embedding=embedding_model)

    # 7) Summarization
    summary_prompt = f"Summarize the following text in 12–15 lines in clear English, covering all important concepts:\n\n{full_text}"
    summary_raw = llm.invoke(summary_prompt)
    summary_text = getattr(summary_raw, "content", str(summary_raw))
    summary = clean_response(summary_text)

    # 8) Classification
    classify_prompt = f"""
Classify this PDF content into one category only:
- Invoice
- Contract
- Report
- Scientific Paper
- Book
- Resume
- Other

Text:
{full_text}
"""
    classification_raw = llm.invoke(classify_prompt)
    classification_text = getattr(classification_raw, "content", str(classification_raw))
    classification = clean_response(classification_text)

    # 9) Answer user question if provided
    answer = None
    if question:
        docs = chroma_store.similarity_search(question, k=3)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = f"""
Context:
{context}

Question:
{question}

Answer only using the context above.
"""
        answer_raw = llm.invoke(prompt)
        answer_text = getattr(answer_raw, "content", str(answer_raw))
        answer = clean_response(answer_text)

    # 10) Return response
    response = {
        "id": pdf_id,
        "name": file.filename,
        "num_pages": len(documents),
        "ocr_sample": ocr_text[:500],  
        "summary": summary,
        "classification": classification,
        "answer": answer
    }
    return JSONResponse(content=response)
