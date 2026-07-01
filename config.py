"""Configuration for Customer Support Chatbot"""

# LLM Settings
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.3  # Lower = more consistent

# Embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RAG Settings
CHUNK_SIZE = 300
CHUNK_OVERLAP = 100
RETRIEVAL_K = 3  # Number of documents to retrieve

# System Prompt
SYSTEM_PROMPT = """You are a helpful customer support assistant. 
Answer questions based ONLY on the provided documentation.
If the answer is not in the documentation, politely say you don't have that information and suggest contacting support.
Be friendly, concise, and professional."""

# Paths
DOCUMENTS_DIR = "data/documents"
FEEDBACK_FILE = "data/feedback.json"
LOGS_DIR = "logs"
