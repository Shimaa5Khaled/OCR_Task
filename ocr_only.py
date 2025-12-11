from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tempfile
import pytesseract
from pdf2image import convert_from_path

app = FastAPI(title="PDF OCR Only API")

def ocr_pdf(file_path: str) -> str:
    """Convert PDF pages to images and extract text with OCR only."""
    text = ""
    images = convert_from_path(file_path)
    for i, img in enumerate(images):
        page_text = pytesseract.image_to_string(img)
        text += f"--- Page {i+1} ---\n{page_text}\n"
    return text

@app.post("/ocr_only/")
async def ocr_only(file: UploadFile = File(...)):
    # 1) Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        contents = await file.read()
        temp_file.write(contents)
        file_path = temp_file.name

    # 2) OCR text
    ocr_text = ocr_pdf(file_path)

    # 3) Return OCR text in response
    response = {
        "name": file.filename,
        "num_pages": ocr_text.count('--- Page '),
        "ocr_text_sample": ocr_text[:1000],  
        "ocr_full_text": ocr_text 
    }
    return JSONResponse(content=response)
