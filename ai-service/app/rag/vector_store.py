# import faiss
# import numpy as np
# import os
# import pickle
# from app.rag.embedder import get_embeddings

# INDEX_PATH = "faiss_index"
# DATA_STORE_PATH = "stored_data.pkl"

# index = None
# stored_data = []


# def load_index():
#     global index, stored_data

#     if os.path.exists(INDEX_PATH) and os.path.exists(DATA_STORE_PATH):
#         index = faiss.read_index(INDEX_PATH)

#         with open(DATA_STORE_PATH, "rb") as f:
#             stored_data = pickle.load(f)

#         print("FAISS index loaded from disk.")
#     else:
#         print("No existing FAISS index found.")


# def add_to_index(texts: list[str], source_name: str):
#     global index, stored_data

#     embeddings = get_embeddings(texts)
#     embeddings_np = np.array(embeddings)

#     dimension = embeddings_np.shape[1]

#     if index is None:
#         index = faiss.IndexFlatL2(dimension)
#     index.add(embeddings_np)

#     # store metadata
#     for text in texts:
#         stored_data.append({
#             "content": text,
#             "source": source_name
#         })

#     # persist to disk
#     faiss.write_index(index, INDEX_PATH)

#     with open(DATA_STORE_PATH, "wb") as f:
#         pickle.dump(stored_data, f)


# def search(query: str, k: int = 3):
#     global index, stored_data

#     if index is None:
#         raise ValueError("Index not loaded. Upload documents first.")

#     query_vector = get_embeddings([query])
#     distances, indices = index.search(np.array(query_vector), k)

#     results = []
#     for idx in indices[0]:
#         if idx < len(stored_data):
#             results.append(stored_data[idx])

#     return results

import faiss
import numpy as np
import os
import pickle

from app.rag.embedder import get_embeddings

index = None
documents_store = []

INDEX_PATH = "faiss_index.bin"
DOCS_PATH = "documents.pkl"


def create_index(split_docs):

    global index, documents_store

    texts = [doc.page_content for doc in split_docs]

    embeddings = get_embeddings(texts)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    documents_store = [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown")
        }
        for doc in split_docs
    ]

    # Save to disk
    faiss.write_index(index, INDEX_PATH)
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(documents_store, f)

    print("FAISS index saved to disk.")


def load_index():
    global index, documents_store

    if os.path.exists(INDEX_PATH) and os.path.exists(DOCS_PATH):
        index = faiss.read_index(INDEX_PATH)

        with open(DOCS_PATH, "rb") as f:
            documents_store = pickle.load(f)

        print("FAISS index loaded from disk.")


def search(query: str, k: int = 3):

    global index

    if index is None:
        load_index()

    if index is None:
        return []

    query_vector = get_embeddings([query])
    query_vector = np.array(query_vector).astype("float32")

    distances, indices = index.search(query_vector, k)

    results = []
    for idx in indices[0]:
        if idx < len(documents_store):
            results.append(documents_store[idx])

    return results