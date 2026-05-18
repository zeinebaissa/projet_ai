"""
Chargement et parsing des documents (PDF, TXT) pour TutorBot AI.
"""

import logging
import os
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

logger = logging.getLogger(__name__)


def load_documents(file_paths: list[str]) -> list[Document]:
    """
    Charge une liste de fichiers (PDF ou TXT) et retourne des Documents LangChain.

    Args:
        file_paths: Liste des chemins absolus vers les fichiers.

    Returns:
        Liste de Document LangChain avec metadata (source, page).

    Raises:
        RuntimeError: Si un fichier ne peut pas être chargé.
    """
    documents = []

    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"Fichier introuvable : {file_path}")
            continue

        file_name = os.path.basename(file_path)
        extension = os.path.splitext(file_path)[1].lower()

        try:
            if extension == ".pdf":
                logger.info(f"Chargement PDF : {file_name}")
                loader = PyPDFLoader(file_path)
                pages = loader.load()
                for page in pages:
                    page.metadata["source"] = file_name
                    if "page" not in page.metadata:
                        page.metadata["page"] = 0
                documents.extend(pages)
                logger.info(f"  → {len(pages)} pages chargées depuis {file_name}")

            elif extension == ".txt":
                logger.info(f"Chargement TXT : {file_name}")
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = file_name
                    doc.metadata["page"] = 1
                documents.extend(docs)
                logger.info(f"  → {len(docs)} document(s) chargé(s) depuis {file_name}")

            else:
                logger.warning(f"Format non supporté ignoré : {extension} ({file_name})")

        except Exception as e:
            logger.error(f"Erreur lors du chargement de {file_name} : {e}")
            raise RuntimeError(f"Impossible de charger {file_name} : {e}") from e

    logger.info(f"Total chargé : {len(documents)} document(s) depuis {len(file_paths)} fichier(s)")
    return documents
