# Script de création de la base de données
# Ce script crée toutes les tables définies dans les modèles ORM.
# À exécuter une seule fois pour initialiser la base de données

import sys
import os

# ajout du répertoire racine au path pour les imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.database import engine, Base

from app.models.client import Client, Profil, DonneeFinanciere

def create_tables():
    """
    crée toutes les tables définies dans les modèles ORM.
    si les tables existent déjà: elles ne sont pas recréées
    """
    print("=" * 55)
    print("  CRÉATION DE LA BASE DE DONNÉES")
    print("=" * 55)

    print("\n  Tables à créer :")
    for table_name in Base.metadata.tables.keys():
        print(f"    - {table_name}")

    # création des tables
    Base.metadata.create_all(bind=engine)

    print("\n✔  Base de données créée avec succès !")
    print(f"   Fichier : fastia.db")
    print(f"""
  Structure :
  ┌─────────────────────────────────────────────────────┐
  │ clients            (id, nom, prenom, age, sexe...)  │
  │ profils            (id, client_id, region, ...)     │
  │ donnees_financieres (id, client_id, revenu, ...)    │
  └─────────────────────────────────────────────────────┘

  Relations :
    clients 1 ──── 1 profils
    clients 1 ──── 1 donnees_financieres
""")

if __name__ == "__main__":
    create_tables()