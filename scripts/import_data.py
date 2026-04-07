# =============================================================================
# scripts/import_data.py
# Script d'import des données CSV dans la base de données
# =============================================================================
# Ce script lit le fichier CSV source, applique un nettoyage minimal,
# puis insère les données dans les 3 tables via les modèles ORM.
# =============================================================================

import sys
import os
import pandas as pd
import numpy as np

# Ajout du répertoire racine au path pour les imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.database import SessionLocal, engine, Base
from app.models.client import Client, Profil, DonneeFinanciere

# ── Paramètre ───────────────────────────────────────────────────────────────
FICHIER_CSV = "data-all-684bf775c031b265646213-5-692db467bf949154256294.csv"

def nettoyer_booleen(valeur, valeur_vrai="oui"):
    """Convertit une valeur oui/non en booléen."""
    if pd.isna(valeur):
        return False
    return str(valeur).strip().lower() == valeur_vrai.lower()

def nettoyer_float(valeur):
    """Retourne None si la valeur est NaN, sinon le float."""
    if pd.isna(valeur):
        return None
    return float(valeur)

def nettoyer_str(valeur):
    """Retourne None si la valeur est NaN, sinon la chaîne nettoyée."""
    if pd.isna(valeur):
        return None
    return str(valeur).strip()

def importer_donnees():
    """
    lire le CSV, nettoyer les données et les insère en base via l'ORM.
    """
    print("=" * 65)
    print("  IMPORT DES DONNÉES CSV → BASE DE DONNÉES")
    print("=" * 65)

    # ── Chargement du CSV ──────────────────────────────────────────────────
    print(f"\n[1/4] Chargement du fichier : {FICHIER_CSV}")
    df = pd.read_csv(FICHIER_CSV)
    print(f"      ✔  {df.shape[0]} lignes × {df.shape[1]} colonnes chargées")

    # ── création des tables si elles n'existent pas ────────────────────────
    Base.metadata.create_all(bind=engine)

    # ── ouverture de la session ────────────────────────────────────────────
    db = SessionLocal()

    # ── vérification si la base est déjà peuplée ──────────────────────────
    nb_existants = db.query(Client).count()
    if nb_existants > 0:
        print(f"\n⚠  La base contient déjà {nb_existants} clients.")
        reponse = input("   Voulez-vous réimporter ? (o/n) : ").strip().lower()
        if reponse != "o":
            print("   Import annulé.")
            db.close()
            return

        # suppression des données existantes
        db.query(DonneeFinanciere).delete()
        db.query(Profil).delete()
        db.query(Client).delete()
        db.commit()
        print("   ✔  Données existantes supprimées.")

    print(f"\n[2/4] Nettoyage et insertion des données...")

    nb_inseres  = 0
    nb_erreurs  = 0
    lot_size    = 500 # insertion par lots pour les performances

    clients_lot            = []
    profils_lot            = []
    donnees_financieres_lot = []

    for idx, row in df.iterrows():
        try:
            # création du client
            client = Client(
                nom                   = nettoyer_str(row["nom"]) or "Inconnu",
                prenom                = nettoyer_str(row["prenom"]) or "Inconnu",
                age                   = int(row["age"]) if pd.notna(row["age"]) else 0,
                sexe                  = nettoyer_str(row["sexe"]) or "H",
                taille                = nettoyer_float(row["taille"]),
                poids                 = nettoyer_float(row["poids"]),
                sport_licence         = nettoyer_booleen(row["sport_licence"]),
                smoker                = nettoyer_booleen(row["smoker"]),
                nationalite_francaise = nettoyer_booleen(row["nationalité_francaise"]),
                date_creation_compte  = nettoyer_str(row["date_creation_compte"]),
            )
            db.add(client)
            db.flush()  # Pour récupérer l'id généré

            # création du profil
            profil = Profil(
                client_id           = client.id,
                niveau_etude        = nettoyer_str(row["niveau_etude"]),
                region              = nettoyer_str(row["region"]),
                situation_familiale = nettoyer_str(row["situation_familiale"]),
            )
            db.add(profil)

            # création des données financières
            donnee = DonneeFinanciere(
                client_id          = client.id,
                revenu_estime_mois = int(row["revenu_estime_mois"]) if pd.notna(row["revenu_estime_mois"]) else None,
                historique_credits = nettoyer_float(row["historique_credits"]),
                risque_personnel   = nettoyer_float(row["risque_personnel"]),
                score_credit       = nettoyer_float(row["score_credit"]),
                loyer_mensuel      = nettoyer_float(row["loyer_mensuel"]),
                montant_pret       = nettoyer_float(row["montant_pret"]),
            )
            db.add(donnee)

            nb_inseres += 1

            # commit par lots
            if nb_inseres % lot_size == 0:
                db.commit()
                print(f"      {nb_inseres} / {len(df)} lignes insérées...", end="\r")

        except Exception as e:
            nb_erreurs += 1
            db.rollback()
            if nb_erreurs <= 3:
                print(f"\n      ⚠  Erreur ligne {idx} : {e}")

    # commit final
    db.commit()
    db.close()

    print(f"\n\n[3/4] Vérification...")

    # vérification
    db = SessionLocal()
    nb_clients  = db.query(Client).count()
    nb_profils  = db.query(Profil).count()
    nb_finances = db.query(DonneeFinanciere).count()
    db.close()

    print(f"\n[4/4] Résumé de l'import :")
    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │ clients             : {nb_clients:<6} enregistrements       │
  │ profils             : {nb_profils:<6} enregistrements       │
  │ donnees_financieres : {nb_finances:<6} enregistrements       │
  │ erreurs             : {nb_erreurs:<6}                        │
  └─────────────────────────────────────────────────────┘
""")
    print("  Import terminé ✅")

if __name__ == "__main__":
    importer_donnees()