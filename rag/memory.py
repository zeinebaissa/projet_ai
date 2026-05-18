"""
Mémoire conversationnelle pour TutorBot AI.
Implémentation simple avec deque — compatible langchain 1.x.
"""

import logging
from collections import deque
from config import MEMORY_WINDOW

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Gestion de la mémoire conversationnelle fenêtrée.
    Conserve les N derniers échanges pour contextualiser les questions suivantes.
    """

    def __init__(self, window_size: int = MEMORY_WINDOW) -> None:
        """
        Initialise la mémoire avec une fenêtre glissante.

        Args:
            window_size: Nombre de derniers échanges (human + AI) à conserver.
        """
        self._window_size = window_size
        self._history: deque[tuple[str, str]] = deque(maxlen=window_size)
        logger.info(f"Mémoire conversationnelle initialisée (fenêtre = {window_size} échanges).")

    def get_history_as_string(self) -> str:
        """
        Retourne l'historique de conversation formaté en texte.
        Prêt à être injecté dans le prompt du LLM.

        Returns:
            Chaîne de caractères avec l'historique des échanges,
            ou une chaîne vide si aucun historique.
        """
        if not self._history:
            return ""
        parts = []
        for human_msg, ai_msg in self._history:
            parts.append(f"Étudiant: {human_msg}")
            parts.append(f"TutorBot: {ai_msg}")
        return "\n".join(parts)

    def save_exchange(self, human_msg: str, ai_msg: str) -> None:
        """
        Sauvegarde un échange question/réponse dans la mémoire.

        Args:
            human_msg: La question posée par l'étudiant.
            ai_msg: La réponse générée par TutorBot.
        """
        self._history.append((human_msg, ai_msg))
        logger.debug("Échange sauvegardé en mémoire.")

    def clear(self) -> None:
        """Réinitialise complètement l'historique de la conversation."""
        self._history.clear()
        logger.info("Mémoire conversationnelle réinitialisée.")

    @property
    def window_size(self) -> int:
        """Retourne la taille de la fenêtre de mémoire."""
        return self._window_size
