import faiss
import numpy as np

# store chunks globally (for now)
stored_chunks = []
faiss_index = None


def create_faiss_index(embeddings):
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index


def store_chunks(chunks):
    global stored_chunks
    stored_chunks = chunks


def store_index(index):
    global faiss_index
    faiss_index = index


def get_chunks():
    return stored_chunks


def get_index():
    return faiss_index


def search_query(query_embedding, index, chunks, k=2):
    D, I = index.search(query_embedding.reshape(1, -1), k)
    results = []

    for idx in I[0]:
        if idx < len(chunks):
            results.append(chunks[idx])

    return results