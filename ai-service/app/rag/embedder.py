from sentence_transformers import SentenceTransformer

# Load model once globally
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embeddings(texts: list[str]):
    return model.encode(texts)