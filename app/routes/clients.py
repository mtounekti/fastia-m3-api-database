# Routes FastAPI – Gestion des clients
# Routes disponibles :
#   GET    /clients           → Liste paginée des clients
#   GET    /clients/{id}      → Détail d'un client
#   GET    /clients/stats     → Statistiques globales
#   POST   /clients           → Créer un nouveau client
#   DELETE /clients/{id}      → Supprimer un client

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List, Optional

from app.config.database import get_db
from app.models.client import Client, Profil, DonneeFinanciere
from app.models.schemas import (
    ClientCreate, ClientResponse, ClientListResponse
)

# création du router avec préfixe et tag pour Swagger
router = APIRouter(prefix="/clients", tags=["Clients"])


# GET /clients – Liste paginée des clients

@router.get("/", response_model=List[ClientListResponse], summary="Lister les clients")
def lister_clients(
    skip:   int = Query(default=0,   ge=0,  description="Nombre d'éléments à ignorer"),
    limit:  int = Query(default=10,  ge=1, le=100, description="Nombre max de résultats"),
    region: Optional[str] = Query(default=None, description="Filtrer par région"),
    sexe:   Optional[str] = Query(default=None, description="Filtrer par sexe (H/F)"),
    db:     Session = Depends(get_db)
):
    """
    Retourne la liste paginée des clients.
    Filtres optionnels : région, sexe.
    """
    # Construction de la requête avec jointure sur profil pour la région
    query = db.query(
        Client.id,
        Client.nom,
        Client.prenom,
        Client.age,
        Client.sexe,
        Profil.region
    ).outerjoin(Profil, Client.id == Profil.client_id)

    # Application des filtres
    if region:
        query = query.filter(Profil.region == region)
    if sexe:
        query = query.filter(Client.sexe == sexe)

    resultats = query.offset(skip).limit(limit).all()

    return [
        ClientListResponse(
            id=r.id, nom=r.nom, prenom=r.prenom,
            age=r.age, sexe=r.sexe, region=r.region
        )
        for r in resultats
    ]


# GET /clients/stats – Statistiques globales

@router.get("/stats", summary="Statistiques globales")
def statistiques(db: Session = Depends(get_db)):
    """
    Retourne des statistiques globales sur le dataset.
    """
    nb_total    = db.query(Client).count()
    nb_hommes   = db.query(Client).filter(Client.sexe == "H").count()
    nb_femmes   = db.query(Client).filter(Client.sexe == "F").count()
    age_moyen   = db.query(func.avg(Client.age)).scalar()
    revenu_moyen = db.query(func.avg(DonneeFinanciere.revenu_estime_mois)).scalar()
    pret_moyen  = db.query(func.avg(DonneeFinanciere.montant_pret)).scalar()

    # Répartition par région
    regions = db.query(
        Profil.region,
        func.count(Profil.id).label("nb")
    ).group_by(Profil.region).all()

    return {
        "total_clients":   nb_total,
        "repartition_sexe": {"H": nb_hommes, "F": nb_femmes},
        "age_moyen":        round(age_moyen or 0, 1),
        "revenu_moyen":     round(revenu_moyen or 0, 2),
        "pret_moyen":       round(pret_moyen or 0, 2),
        "repartition_regions": {r.region: r.nb for r in regions if r.region}
    }


# GET /clients/{client_id} – Détails d'un client

@router.get("/{client_id}", response_model=ClientResponse, summary="Détail d'un client")
def obtenir_client(client_id: int, db: Session = Depends(get_db)):
    """
    Retourne le détail complet d'un client par son ID,
    incluant son profil et ses données financières.
    """
    client = db.query(Client).filter(Client.id == client_id).first()

    if not client:
        raise HTTPException(
            status_code=404,
            detail=f"Client {client_id} introuvable"
        )

    return client


# POST /clients: Créer un nouveau client

@router.post("/", response_model=ClientResponse, status_code=201,
             summary="Créer un client")
def creer_client(client_data: ClientCreate, db: Session = Depends(get_db)):
    """
    Crée un nouveau client avec son profil et ses données financières.
    """
    nouveau_client = Client(
        nom                   = client_data.nom,
        prenom                = client_data.prenom,
        age                   = client_data.age,
        sexe                  = client_data.sexe,
        taille                = client_data.taille,
        poids                 = client_data.poids,
        sport_licence         = client_data.sport_licence,
        smoker                = client_data.smoker,
        nationalite_francaise = client_data.nationalite_francaise,
        date_creation_compte  = client_data.date_creation_compte,
    )
    db.add(nouveau_client)
    db.flush()

    # création du profil si fourni
    if client_data.profil:
        profil = Profil(
            client_id           = nouveau_client.id,
            niveau_etude        = client_data.profil.niveau_etude,
            region              = client_data.profil.region,
            situation_familiale = client_data.profil.situation_familiale,
        )
        db.add(profil)

    if client_data.donnee_financiere:
        donnee = DonneeFinanciere(
            client_id          = nouveau_client.id,
            revenu_estime_mois = client_data.donnee_financiere.revenu_estime_mois,
            historique_credits = client_data.donnee_financiere.historique_credits,
            risque_personnel   = client_data.donnee_financiere.risque_personnel,
            score_credit       = client_data.donnee_financiere.score_credit,
            loyer_mensuel      = client_data.donnee_financiere.loyer_mensuel,
            montant_pret       = client_data.donnee_financiere.montant_pret,
        )
        db.add(donnee)

    db.commit()
    db.refresh(nouveau_client)

    return nouveau_client


# DELETE /clients/{client_id}

@router.delete("/{client_id}", status_code=204, summary="Supprimer un client")
def supprimer_client(client_id: int, db: Session = Depends(get_db)):
    """
    Supprime un client et toutes ses données associées
    """
    client = db.query(Client).filter(Client.id == client_id).first()

    if not client:
        raise HTTPException(
            status_code=404,
            detail=f"Client {client_id} introuvable"
        )

    db.delete(client)
    db.commit()

    return None