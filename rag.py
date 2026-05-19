import os
from anthropic import Anthropic
from dotenv import load_dotenv
load_dotenv()
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

client = Anthropic()
chroma = chromadb.Client()
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma.get_or_create_collection("docs", embedding_function=ef)

def load_text(filepath):
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() for page in reader.pages)
    with open(filepath, "r") as f:
        return f.read()

def chunk_text(text, size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def index_document(filepath):
    print(f"Indexing {filepath}...")
    text = load_text(filepath)
    chunks = chunk_text(text)
    ids = [f"{os.path.basename(filepath)}_chunk_{i}" for i in range(len(chunks))]
    collection.upsert(documents=chunks, ids=ids)
    print(f"Indexed {len(chunks)} chunks.")

def ask(question):
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system=f"Jawab pertanyaan berdasarkan konteks berikut:\n\n{context}",
        messages=[{"role": "user", "content": question}]
    )
    return response.content[0].text

# Index dokumen
index_document("docs/sample.txt")

print("\n" + "="*50)
print("  RAG Chatbot - Tanya dokumen kamu!")
print("  Ketik 'exit' untuk keluar")
print("="*50 + "\n")

while True:
    question = input("Pertanyaan: ").strip()
    if not question:
        continue
    if question.lower() == "exit":
        print("Sampai jumpa!")
        break
    print(f"\nJawaban: {ask(question)}\n")
