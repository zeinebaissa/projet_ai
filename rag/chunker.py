"""
Chunking avancé des documents pour TutorBot AI.
Supporte le découpage avec overlap et la détection dynamique.
"""

import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE

logger = logging.getLogger(__name__)


def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Découpe les documents en chunks avec overlap et chunking dynamique.

    - Si un document fait moins de MIN_CHUNK_SIZE caractères, il est conservé entier.
    - Sinon, découpage avec RecursiveCharacterTextSplitter.
    - Chaque chunk reçoit un chunk_id unique basé sur la source et l'index.

    Args:
        docs: Liste de Documents LangChain à découper.

    Returns:
        Liste de chunks (Documents) avec metadata enrichies (chunk_id).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
        length_function=len,
    )

    all_chunks = []
    chunk_counter: dict[str, int] = {}

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        text_length = len(doc.page_content)

        if text_length < MIN_CHUNK_SIZE:
            # Chunking dynamique : document trop court, on le garde tel quel
            chunk_index = chunk_counter.get(source, 0)
            chunk_id = f"{source}_chunk_{chunk_index}"
            chunk_counter[source] = chunk_index + 1

            chunk = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "chunk_id": chunk_id,
                },
            )
            all_chunks.append(chunk)
            logger.debug(f"Document court conservé entier : {chunk_id} ({text_length} chars)")
        else:
            # Découpage standard avec overlap
            sub_docs = splitter.split_documents([doc])
            for sub_doc in sub_docs:
                chunk_index = chunk_counter.get(source, 0)
                chunk_id = f"{source}_chunk_{chunk_index}"
                chunk_counter[source] = chunk_index + 1

                sub_doc.metadata = {
                    **sub_doc.metadata,
                    "source": source,
                    "chunk_id": chunk_id,
                }
                all_chunks.append(sub_doc)

    logger.info(
        f"Chunking terminé : {len(docs)} document(s) → {len(all_chunks)} chunk(s) "
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return all_chunks
