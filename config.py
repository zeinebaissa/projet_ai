"""
TutorBot AI — Configuration centralisée.
Toutes les constantes du projet sont définies ici.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# --- Chemins ---
CHROMA_DB_PATH = "./chroma_db"
UPLOADS_PATH = "./uploads"

# --- Modèles ---
LLM_MODEL = "llama-3.3-70b-versatile"
EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- Chunking ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_CHUNK_SIZE = 300  # En dessous de cette taille, pas de découpage

# --- Retrieval ---
TOP_K_RETRIEVAL = 10   # Nombre de chunks récupérés par chaque retriever
TOP_K_RERANK = 4       # Nombre final après reranking

# --- Mémoire ---
MEMORY_WINDOW = 5      # Nombre de derniers échanges conservés

# --- Logging ---
LOG_LEVEL = "INFO"
