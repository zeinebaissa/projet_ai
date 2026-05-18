"""
Génération des embeddings via HuggingFace sentence-transformers pour TutorBot AI.
Implémente le pattern Singleton pour ne charger le modèle qu'une seule fois.
"""

import logging
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import EMBEDDINGS_MODEL

logger = logging.getLogger(__name__)


class Embedder:
    """
    Wrapper Singleton autour de HuggingFaceEmbeddings.
    Le modèle est chargé une seule fois et réutilisé pour toutes les requêtes.
    """

    _instance: "Embedder | None" = None
    _embedding_model: HuggingFaceEmbeddings | None = None

    def __new__(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load_model(self) -> None:
        """Charge le modèle d'embeddings si ce n'est pas déjà fait."""
        if self._embedding_model is None:
            logger.info(f"Chargement du modèle d'embeddings : {EMBEDDINGS_MODEL}")
            self._embedding_model = HuggingFaceEmbeddings(
                model_name=EMBEDDINGS_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("Modèle d'embeddings chargé avec succès.")

    @property
    def model(self) -> HuggingFaceEmbeddings:
        """Retourne le modèle HuggingFaceEmbeddings (chargé à la demande)."""
        self._load_model()
        return self._embedding_model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Génère les embeddings pour une liste de textes.

        Args:
            texts: Liste de chaînes à encoder.

        Returns:
            Liste de vecteurs d'embeddings.
        """
        self._load_model()
        logger.debug(f"Encodage de {len(texts)} texte(s)...")
        return self._embedding_model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """
        Génère l'embedding pour une requête unique.

        Args:
            text: La requête à encoder.

        Returns:
            Vecteur d'embedding de la requête.
        """
        self._load_model()
        return self._embedding_model.embed_query(text)
