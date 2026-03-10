from langchain.schema import Document
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_splitter import split_documents
from app.rag.vector_store import create_index

def build_index_from_pdf(file_path: str):

    print("Loading PDF...")
    text = load_pdf(file_path)

    # Wrap into Document object
    documents = [
        Document(
            page_content=text,
            metadata={"source": file_path}
        )
    ]

    print("Splitting into chunks...")
    split_docs = split_documents(documents)

    print(f"Total chunks: {len(split_docs)}")

    create_index(split_docs)

    print("Index created successfully.")