import chromadb
from embedding import get_embedding
import time

# Initialize ChromaDB
# NOTE: ChromaDB client is initialized once globally
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="pdf_chunks")

"""def add_chunks(chunks):
    for i, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[emb]
        )
        time.sleep(1)  # small delay to avoid overload"""


def add_chunks(chunks, batch_size=20):
    """
    Add chunks to ChromaDB safely in small batches.
    Includes cleaning, size limiting, and error handling for stability.
    """

    # Use lists to collect batch data for an efficient single call to collection.add()
    batch_ids = []
    batch_documents = []
    batch_embeddings = []

    # Safety parameter: Maximum number of words allowed per chunk for embedding
    MAX_WORDS_PER_EMBEDDING = 500

    print(f"Starting to process {len(chunks)} chunks in batches...")

    for i, chunk in enumerate(chunks):
        try:
            # 1. Cleaning and Validation
            # Replace form-feed character (\x0c) which often comes from PDF/OCR
            clean_chunk = chunk.replace("\x0c", " ").strip()

            if not clean_chunk:
                print(f"⚠️ Skipping empty or whitespace-only chunk {i}")
                continue

            # 2. Limit Chunk Size for Stability
            words = clean_chunk.split()
            if len(words) > MAX_WORDS_PER_EMBEDDING:
                clean_chunk = " ".join(words[:MAX_WORDS_PER_EMBEDDING])
                print(f"✂️ Chunk {i} trimmed from {len(words)} to {MAX_WORDS_PER_EMBEDDING} words.")

            # 3. Generate Embedding (CRITICAL BLOCK)
            # This try/except specifically handles the low-level Access Violation 0xC0000005
            try:
                emb = get_embedding(clean_chunk)
            except Exception as e:
                # This catches the memory/dependency crash from sentence-transformers/PyTorch
                print(f"❌ FATAL EMBEDDING ERROR on chunk {i} ({e}). Skipping chunk.")
                print(
                    "HINT: The memory error likely requires reinstalling PyTorch/TensorFlow or using a smaller model.")
                continue

                # 4. Add to Batch Lists
            batch_ids.append(str(i))
            batch_documents.append(clean_chunk)
            batch_embeddings.append(emb)

            # 5. Execute Batch Insertion
            if (i + 1) % batch_size == 0 or i == len(chunks) - 1:
                if batch_ids:
                    collection.add(
                        ids=batch_ids,
                        documents=batch_documents,
                        embeddings=batch_embeddings
                    )
                    print(f"✅ Processed and stored batch, total chunks: {i + 1}/{len(chunks)}")

                    # Reset batch lists after successful insertion
                    batch_ids = []
                    batch_documents = []
                    batch_embeddings = []

            # Small delay to avoid overloading system resources during repeated IO/processing
            time.sleep(0.1)

        except Exception as e:
            # Catch any other unexpected error during iteration
            print(f"❌ Unhandled error adding chunk {i}: {e}")


def retrieve_context(query, top_k=3):
    """Retrieve top-k most relevant chunks for a query"""
    try:
        q_emb = get_embedding(query)
    except Exception as e:
        print(f"❌ Error generating embedding for query: {e}. Cannot retrieve context.")
        return []

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=['documents']
    )
    # The 'documents' field is a list of lists (from batch query), so we return the inner list
    return results.get("documents", [[]])[0]