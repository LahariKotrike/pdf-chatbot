import fitz  # PyMuPDF
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
import faiss

def extract_text_from_pdf(uploaded_file):
    text = ""
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

def split_text(text, chunk_size=1000, overlap=200):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len
    )
    docs = splitter.create_documents([text])
    return docs

def create_embedding_index(chunks):
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [chunk.page_content for chunk in chunks]
    vectors = embedder.encode(texts)

    index = faiss.IndexFlatL2(len(vectors[0]))
    index.add(vectors)
    return index, vectors, texts, embedder