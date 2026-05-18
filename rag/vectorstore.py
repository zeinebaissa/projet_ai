"""
ChromaDB vector store avec persistance sur disque pour TutorBot AI.
"""

import logging
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rag.embedder import Embedder
from config import CHROMA_DB_PATH, TOP_K_RETRIEVAL

logger = logging.getLogger(__name__)

COLLECTION_NAME = "tutorbot_docs"


class VectorStore:
    """
    Gestion du vector store ChromaDB persistant.
    Gère l'ajout, la recherche et la réinitialisation des documents.
    """

    def __init__(self) -> None:
        self._embedder = Embedder()
        self._store: Chroma = self._load_or_create_store()

    def _load_or_create_store(self) -> Chroma:
        """Charge ou crée la base ChromaDB avec persistance sur disque."""
        logger.info(f"Initialisation ChromaDB sur : {CHROMA_DB_PATH}")
        store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self._embedder.model,
            persist_directory=CHROMA_DB_PATH,
        )
        logger.info("ChromaDB prêt.")
        return store

    def add_documents(self, chunks: list[Document]) -> int:
        """
        Ajoute des chunks dans ChromaDB en évitant les doublons.
        La déduplication se fait par chunk_id dans les metadata.

        Args:
            chunks: Liste de Documents (chunks) à indexer.

        Returns:
            Nombre de nouveaux chunks effectivement ajoutés.
        """
        existing_ids = self._get_existing_ids()
        new_chunks = [
            chunk for chunk in chunks
            if chunk.metadata.get("chunk_id") not in existing_ids
        ]

        if not new_chunks:
            logger.info("Aucun nouveau chunk à indexer (tous déjà présents).")
            return 0

        ids = [chunk.metadata["chunk_id"] for chunk in new_chunks]
        self._store.add_documents(documents=new_chunks, ids=ids)

        logger.info(
            f"{len(new_chunks)} chunk(s) ajouté(s) dans ChromaDB "
            f"({len(chunks) - len(new_chunks)} doublon(s) ignoré(s))."
        )
        return len(new_chunks)

    def similarity_search(self, query: str, k: int = TOP_K_RETRIEVAL) -> list[Document]:
        """
        Recherche les k documents les plus similaires à la requête.

        Args:
            query: La requête de recherche.
            k: Nombre de résultats à retourner.

        Returns:
            Liste de Documents triés par similarité décroissante.
        """
        logger.debug(f"Recherche vectorielle (top {k}) : '{query[:60]}...'")
        return self._store.similarity_search(query, k=k)

    def reset(self) -> None:
        """
        Vide entièrement la base ChromaDB.
        Utile pour les tests ou pour repartir de zéro.
        """
        logger.warning("Réinitialisation de la base ChromaDB...")
        self._store.delete_collection()
        self._store = self._load_or_create_store()
        logger.info("Base ChromaDB réinitialisée.")

    def get_all_sources(self) -> list[str]:
        """
        Retourne la liste dédupliquée des fichiers sources indexés.

        Returns:
            Liste des noms de fichiers uniques présents dans la base.
        """
        try:
            collection = self._store.get()
            metadatas = collection.get("metadatas", [])
            sources = {meta.get("source", "unknown") for meta in metadatas if meta}
            return sorted(sources)
        except Exception as e:
            logger.error(f"Erreur lors de la récupération des sources : {e}")
            return []

    def get_all_chunks(self) -> list[Document]:
        """
        Retourne tous les chunks stockés dans ChromaDB.
        Utilisé pour initialiser le BM25Retriever.

        Returns:
            Liste complète de tous les Documents indexés.
        """
        try:
            collection = self._store.get()
            documents = collection.get("documents", [])
            metadatas = collection.get("metadatas", [])
            return [
                Document(page_content=doc, metadata=meta or {})
                for doc, meta in zip(documents, metadatas)
            ]
        except Exception as e:
            logger.error(f"Erreur lors de la récupération des chunks : {e}")
            return []

    def _get_existing_ids(self) -> set[str]:
        """Retourne l'ensemble des chunk_id déjà présents dans la base."""
        try:
            collection = self._store.get()
            return set(collection.get("ids", []))
        except Exception:
            return set()
