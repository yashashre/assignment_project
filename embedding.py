from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL

# Initialize embedding model
#embed_model = SentenceTransformer(EMBED_MODEL)
# Force CPU
embed_model = SentenceTransformer(EMBED_MODEL,device="cpu")

def get_embedding(text):
    """Generate embedding vector for given text"""
    return embed_model.encode(text).tolist()