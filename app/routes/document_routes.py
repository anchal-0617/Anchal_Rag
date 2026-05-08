from fastapi import APIRouter, UploadFile, File
from app.services.chunker import chunk_text
from app.services.embedding_service import create_embeddings
from app.services.faiss_service import create_faiss_index, store_chunks, store_index
from app.services.extractor import extract_text

import os
import shutil
import numpy as np
import re

router = APIRouter()

UPLOAD_DIR = "storage/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def extract_special_chunks(text):
    special_chunks = []

    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    urls = re.findall(r"https?://[^\s]+|www\.[^\s]+", text)
    phones = re.findall(r"\+?\d[\d\s-]{8,}\d", text)

    if emails:
        special_chunks.append("Email: " + ", ".join(emails))

    if urls:
        special_chunks.append("Links: " + ", ".join(urls))

    if phones:
        special_chunks.append("Phone: " + ", ".join(phones))

    return special_chunks


@router.post("/upload-doc")
async def upload_document(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(file_path)

    if text == "Unsupported file type":
        return {"error": "Only PDF, DOCX and TXT files are supported"}

    if not text.strip():
        return {"error": "No text found in document"}

    normal_chunks = chunk_text(text)
    special_chunks = extract_special_chunks(text)

    chunks = special_chunks + normal_chunks

    if not chunks:
        return {"error": "No chunks created from document"}

    embeddings = create_embeddings(chunks)
    embeddings = np.array(embeddings).astype("float32")

    index = create_faiss_index(embeddings)

    store_chunks(chunks)
    store_index(index)

    return {
        "message": "File uploaded, processed and indexed successfully",
        "filename": file.filename,
        "total_chunks": len(chunks)
    }