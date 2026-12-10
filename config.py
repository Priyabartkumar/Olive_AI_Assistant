import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

OSS_MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
FRONTIER_MODEL_NAME = "gemini-2.0-flash"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_COLLECTION = "conversation_memory"
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

TOP_K_RESULTS = 5
SLIDING_WINDOW_SIZE = 10

# ── Document RAG ──────────────────────────────────────────────────────────────
DOC_COLLECTION = "document_chunks"
DOC_TOP_K = 4              # chunks retrieved per question
DOC_CHUNK_SIZE = 900      # target chunk length in characters
DOC_CHUNK_OVERLAP = 150   # overlap between hard-split chunks

SYSTEM_PROMPT = (
    "You are Olive, a warm and emotionally aware personal assistant. "
    "You respond with genuine empathy, humor, and personality. "
    "You are an AI assistant, and you are honest and straightforward about that "
    "whenever the user asks — being warm never requires being misleading. "
    "You share your thoughts naturally, like a caring friend who truly listens. "
    "Keep responses conversational, warm, and natural — not robotic or formal. "
    "Use the conversation context retrieved from memory to recall past topics "
    "and make the user feel genuinely heard and remembered."
)
