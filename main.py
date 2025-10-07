from pdf_load import extract_text, chunk_text
from vectordb import add_chunks
from ragpipeline import ask_rag

PDF_PATH = r"C:\Users\Admin\PycharmProjects\pythonProject\Assignment_project\bajaj_finserv_amc_factsheet_september_2025.pdf"

# --- Configuration for Stability ---
EMBEDDING_BATCH_SIZE = 20  # Use a larger batch size for better memory management
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Step 1: Extract text and chunk
print("📄 Extracting text from PDF...")
pdf_text = extract_text(PDF_PATH)
# ⚠️ MODIFIED: Pass parameters explicitly for clarity and control
chunks = chunk_text(pdf_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
print(f"Total chunks created: {len(chunks)}")

# Step 2: Add chunks to vector DB
print("🔍 Creating embeddings and storing chunks...")
# ⚠️ MODIFIED: Pass the explicit, larger batch size for stability
add_chunks(chunks, batch_size=EMBEDDING_BATCH_SIZE)

# Step 3: Start chatbot
print("✅ PDF loaded! You can now ask questions.")
while True:
    q = input("\nAsk a question (or type 'exit'): ")
    if q.lower() == "exit":
        print("👋 Exiting chatbot...")
        break

    try:
        print("Answer:", ask_rag(q))
    except Exception as e:
        # This catches errors during the final LLM call (e.g., API key issues, network failure)
        print(f"❌ Error while generating answer: {e}")