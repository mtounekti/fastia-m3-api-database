# Point d'entrée principal de l'API FastAPI
# Lancement: uvicorn app.main:app --reload
# Documentation Swagger : http://localhost:8000/docs
# Documentation ReDoc   : http://localhost:8000/redoc

from fastapi import FastAPI
from app.config.database import engine, Base
from app.routes import clients

# création automatique des tables au démarrage
Base.metadata.create_all(bind=engine)

# initialisation de l'application FastAPI
app = FastAPI(
    title       = "FastIA – API Données Clients",
    description = """
API REST exposant les données clients nettoyées de FastIA.

## Fonctionnalités

- 📋 **Lister** les clients avec pagination et filtres
- 🔍 **Consulter** le détail d'un client (profil + données financières)
- 📊 **Statistiques** globales sur le dataset
- ➕ **Créer** un nouveau client
- 🗑️ **Supprimer** un client

## Structure de la base de données

```
clients ──── profils
        ──── donnees_financieres
```
    """,
    version     = "1.0.0",
    contact     = {"name": "FastIA", "email": "contact@fastia.com"},
)

app.include_router(clients.router)


@app.get("/", tags=["Accueil"], summary="Accueil de l'API")
def accueil():
    """
    main page de l'API FastIA
    """
    return {
        "message": "Bienvenue sur l'API FastIA 🚀",
        "version": "1.0.0",
        "docs":    "http://localhost:8000/docs",
        "routes":  [
            "GET  /clients          → Liste des clients",
            "GET  /clients/stats    → Statistiques globales",
            "GET  /clients/{id}     → Détail d'un client",
            "POST /clients          → Créer un client",
            "DELETE /clients/{id}  → Supprimer un client",
        ]
    }