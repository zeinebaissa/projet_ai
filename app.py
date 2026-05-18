"""
TutorBot AI — Point d'entrée
Lance le serveur FastAPI avec l'interface web personnalisée.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=7860,
        reload=False,
        log_level="info",
    )
