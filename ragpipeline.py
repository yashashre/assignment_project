from groq import Groq
from config import GROQ_API_KEY, CHAT_MODEL
from vectordb import retrieve_context

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)


def ask_rag(question):
    """Retrieve relevant chunks and ask Groq LLaMA chat model"""

    # NOTE: retrieve_context is modified in vectordb.py to return [] on error.
    context_chunks = retrieve_context(question)

    # ⚠️ ADDED: Check if context retrieval failed
    if not context_chunks:
        return "Sorry, I couldn't retrieve any relevant context to answer your question. The embedding model may have failed."

    context = "\n\n".join(context_chunks)

    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content