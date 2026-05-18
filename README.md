# TutorBot AI — Assistant Pédagogique Intelligent

Système RAG Avancé permettant aux étudiants de toutes universités de poser des questions sur leurs documents de cours (PDF, TXT) et d'obtenir des réponses précises avec citations de sources.

## Stack technique

| Composant | Technologie |
|---|---|
| LLM | Groq API (`llama-3.3-70b-versatile`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector DB | ChromaDB (persistant sur disque) |
| BM25 | `rank-bm25` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Framework | LangChain |
| Interface | Gradio 4.x |

## Fonctionnalités RAG Avancé

- **Chunking avancé** : RecursiveCharacterTextSplitter avec overlap + détection dynamique (documents courts conservés entiers)
- **Recherche hybride** : Vectorielle (ChromaDB) + mots-clés (BM25) avec fusion et déduplication
- **Reranking** : CrossEncoder `ms-marco-MiniLM-L-6-v2` pour un classement précis
- **Mémoire conversationnelle** : Fenêtre glissante des 5 derniers échanges
- **Citations de sources** : Chaque réponse cite le fichier, la page et un extrait

## Installation

### Prérequis

- Python 3.10+
- Clé API Groq gratuite : [console.groq.com](https://console.groq.com)

### Étapes

```bash
# 1. Cloner / télécharger le projet
cd tutorbot

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer la clé API Groq
cp .env.example .env
# Éditer .env et remplacer "your_key_here" par votre vraie clé

# 5. Lancer l'application
python app.py
```

L'interface s'ouvre sur **http://localhost:7860**

## Utilisation

1. **Uploader** un ou plusieurs fichiers PDF/TXT dans le panneau gauche
2. Cliquer sur **"Indexer les documents"** — le pipeline charge, chunke, embède et stocke dans ChromaDB
3. **Poser une question** dans la zone de texte à droite
4. La réponse apparaît avec les **sources citées** (fichier + page + extrait)
5. Continuer la conversation — la mémoire conserve les 5 derniers échanges

## Architecture

```
tutorbot/
├── app.py              # Interface Gradio + point d'entrée
├── config.py           # Configuration centralisée
├── rag/
│   ├── loader.py       # Chargement PDF/TXT
│   ├── chunker.py      # Chunking avec overlap + dynamique
│   ├── embedder.py     # Embeddings HuggingFace (Singleton)
│   ├── vectorstore.py  # ChromaDB (add, search, reset)
│   ├── retriever.py    # Recherche hybride + reranking
│   ├── memory.py       # Mémoire conversationnelle
│   └── pipeline.py     # Orchestrateur principal
├── requirements.txt
├── .env.example
└── chroma_db/          # Base vectorielle (créée automatiquement)
```

## Configuration avancée

Modifier `config.py` pour ajuster :

| Paramètre | Défaut | Description |
|---|---|---|
| `CHUNK_SIZE` | 500 | Taille des chunks en caractères |
| `CHUNK_OVERLAP` | 100 | Chevauchement entre chunks |
| `TOP_K_RETRIEVAL` | 10 | Chunks récupérés par retriever |
| `TOP_K_RERANK` | 4 | Chunks retenus après reranking |
| `MEMORY_WINDOW` | 5 | Nombre d'échanges mémorisés |
