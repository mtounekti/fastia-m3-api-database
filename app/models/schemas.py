# Schémas Pydantic – Validation et sérialisation des données API
# Les schémas Pydantic définissent la structure des données
# requêtes et sortantes de l'API

from pydantic import BaseModel, Field
from typing import Optional


# SCHÉMAS PROFIL
class ProfilBase(BaseModel):
    niveau_etude:        Optional[str] = None
    region:              Optional[str] = None
    situation_familiale: Optional[str] = None

class ProfilCreate(ProfilBase):
    pass

class ProfilResponse(ProfilBase):
    id:        int
    client_id: int

    class Config:
        from_attributes = True


# SCHÉMAS DONNÉE FINANCIÈRE
class DonneeFinanciereBase(BaseModel):
    revenu_estime_mois:  Optional[int]   = None
    historique_credits:  Optional[float] = None
    risque_personnel:    Optional[float] = None
    score_credit:        Optional[float] = None
    loyer_mensuel:       Optional[float] = None
    montant_pret:        Optional[float] = None

class DonneeFinanciereCreate(DonneeFinanciereBase):
    pass

class DonneeFinanciereResponse(DonneeFinanciereBase):
    id:        int
    client_id: int

    class Config:
        from_attributes = True


# SCHÉMAS CLIENT
class ClientBase(BaseModel):
    nom:                   str
    prenom:                str
    age:                   int   = Field(..., ge=18, le=120)
    sexe:                  str   = Field(..., pattern="^[HF]$")
    taille:                Optional[float] = None
    poids:                 Optional[float] = None
    sport_licence:         bool  = False
    smoker:                bool  = False
    nationalite_francaise: bool  = True
    date_creation_compte:  Optional[str] = None

class ClientCreate(ClientBase):
    profil:            Optional[ProfilCreate]            = None
    donnee_financiere: Optional[DonneeFinanciereCreate]  = None

class ClientResponse(ClientBase):
    id:               int
    profil:           Optional[ProfilResponse]            = None
    donnee_financiere: Optional[DonneeFinanciereResponse] = None

    class Config:
        from_attributes = True

class ClientListResponse(BaseModel):
    id:     int
    nom:    str
    prenom: str
    age:    int
    sexe:   str
    region: Optional[str] = None

    class Config:
        from_attributes = True