import streamlit as st
import fitz  # PyMuPDF
from langchain.text_splitter import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from gemini_utils import generate_answer

# Function to extract text from PDF
def extract_text_from_pdf(uploaded_file):
    text = ""
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

# Function to split text into chunks
def split_text(text, chunk_size=1000, overlap=200):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len
    )
    docs = splitter.create_documents([text])
    return docs

# Streamlit UI
st.set_page_config(page_title="📄 Gemini PDF Chatbot")
st.title("📄 Chat with your PDF (Powered by Gemini)")

# Upload
pdf_file = st.file_uploader("Upload your PDF", type="pdf")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
if pdf_file:
    st.info("Processing PDF...")
    raw_text = extract_text_from_pdf(pdf_file)
    if "pdf_name" not in st.session_state or st.session_state.pdf_name != pdf_file.name:
        chunks = split_text(raw_text)
        texts = [chunk.page_content for chunk in chunks]

        st.info("Creating embeddings...")
        #embedder = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = embedder.encode(texts)
        dimension = vectors.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(vectors)

        # Store in session state
        st.session_state.pdf_name = pdf_file.name
        st.session_state.texts = texts
        st.session_state.index = index
        st.success("PDF ready. Ask your questions!")
    else:
        texts = st.session_state.texts
        index = st.session_state.index

    st.success("PDF ready. Ask your questions!")

    # Question input
    query = st.text_input("Ask a question about the PDF:")
    if query:
        query_vector = embedder.encode([query])
        D, I = index.search(query_vector, k=2)
        top_chunks = [texts[i] for i in I[0]]
        context = "\n\n".join(top_chunks)

        st.info("Thinking...")
        answer = generate_answer(context, query)
        st.subheader("📌 Answer:")
        st.write(answer)

