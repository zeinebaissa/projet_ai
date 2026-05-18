"""
Recherche hybride (vectorielle + BM25) avec reranking par CrossEncoder pour TutorBot AI.
C'est le composant clé du RAG Avancé.
"""

import logging
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from rag.vectorstore import VectorStore
from config import TOP_K_RETRIEVAL, TOP_K_RERANK, RERANKER_MODEL

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Retriever hybride combinant recherche vectorielle (ChromaDB) et BM25.
    Les résultats fusionnés sont reranqués par un CrossEncoder.
    """

    def __init__(self, vectorstore: VectorStore, all_chunks: list[Document]) -> None:
        """
        Initialise le retriever hybride.

        Args:
            vectorstore: Instance VectorStore pour la recherche vectorielle.
            all_chunks: Tous les chunks disponibles pour BM25.
        """
        self._vectorstore = vectorstore
        self._all_chunks = all_chunks

        logger.info(f"Initialisation BM25 avec {len(all_chunks)} chunks...")
        tokenized_corpus = [doc.page_content.lower().split() for doc in all_chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

        logger.info(f"Chargement du reranker : {RERANKER_MODEL}")
        self._cross_encoder = CrossEncoder(RERANKER_MODEL)
        logger.info("HybridRetriever prêt.")

    def retrieve(self, query: str, top_k_final: int = TOP_K_RERANK) -> list[Document]:
        """
        Pipeline de récupération hybride :
        1. Recherche vectorielle (top K depuis ChromaDB)
        2. Recherche BM25 (top K depuis le corpus local)
        3. Fusion et déduplication des résultats
        4. Reranking par CrossEncoder
        5. Retourne les top_k_final meilleurs chunks

        Args:
            query: La question de l'utilisateur.
            top_k_final: Nombre de chunks à retourner après reranking.

        Returns:
            Liste triée des meilleurs chunks pertinents.
        """
        if not self._all_chunks:
            logger.warning("Aucun document indexé — impossible de récupérer des chunks.")
            return []

        vector_results = self._vectorstore.similarity_search(query, k=TOP_K_RETRIEVAL)
        logger.debug(f"Vectorielle : {len(vector_results)} chunk(s) récupéré(s)")

        bm25_results = self._bm25_search(query, k=TOP_K_RETRIEVAL)
        logger.debug(f"BM25 : {len(bm25_results)} chunk(s) récupéré(s)")

        seen_ids: set[str] = set()
        merged: list[Document] = []
        for doc in vector_results + bm25_results:
            chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                merged.append(doc)

        logger.debug(f"Après fusion/déduplication : {len(merged)} chunk(s) uniques")

        if not merged:
            return []

        pairs = [(query, doc.page_content) for doc in merged]
        scores = self._cross_encoder.predict(pairs)

        ranked = sorted(zip(scores, merged), key=lambda x: x[0], reverse=True)
        top_docs = [doc for _, doc in ranked[:top_k_final]]

        logger.info(
            f"Retrieval terminé : {len(merged)} candidats → {len(top_docs)} chunks retenus après reranking"
        )
        return top_docs

    def _bm25_search(self, query: str, k: int) -> list[Document]:
        """
        Effectue une recherche BM25 sur le corpus local.

        Args:
            query: La requête de recherche.
            k: Nombre de documents à retourner.

        Returns:
            Liste des k meilleurs documents selon BM25.
        """
        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._all_chunks[i] for i in top_indices if scores[i] > 0]
