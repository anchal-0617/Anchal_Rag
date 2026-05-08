from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np

from app.services.embedding_service import model
from app.services.faiss_service import get_chunks, get_index, search_query
from app.services.answer_service import generate_answer

router = APIRouter()


class QueryRequest(BaseModel):
    question: str


def is_greeting(question):
    q = question.lower().strip()
    greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening"]
    return q in greetings


def is_thanks(question):
    q = question.lower().strip()
    thanks = ["thanks", "thank you", "thankyou", "thx", "thank u"]
    return q in thanks


def wants_summary(question):
    q = question.lower()
    return "summary" in q or "summarize" in q or "overview" in q


def wants_word_count(question):
    q = question.lower()
    return "word count" in q or "how many words" in q or "total words" in q


@router.post("/ask")
def ask_question(request: QueryRequest):
    question = request.question.strip()

    if is_greeting(question):
        return {
            "question": question,
            "answer": "Hello! Upload a document and ask me anything about it.",
            "sources": []
        }

    if is_thanks(question):
        return {
            "question": question,
            "answer": "You're welcome! Let me know if you want to ask anything else from the document.",
            "sources": []
        }

    chunks = get_chunks()
    index = get_index()

    if not chunks or index is None:
        return {"error": "No document uploaded yet"}

    full_text = " ".join(chunks)

    if wants_word_count(question):
        total_words = len(full_text.split())
        return {
            "question": question,
            "answer": f"The uploaded document contains approximately {total_words} words.",
            "sources": []
        }

    if wants_summary(question):
        summary_chunks = chunks[:6]
        answer = generate_answer(
            "Provide a clear short summary and overview of this document.",
            summary_chunks
        )
        return {
            "question": question,
            "answer": answer,
            "sources": summary_chunks
        }

    query_embedding = model.encode(question)
    query_embedding = np.array(query_embedding).astype("float32")

    results = search_query(query_embedding, index, chunks, k=5)

    answer = generate_answer(question, results)

    return {
        "question": question,
        "answer": answer,
        "sources": results
    }