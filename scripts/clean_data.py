# Nettoyage du CSV source avant import en base de données
# Ce script applique le pipeline de nettoyage sur le CSV brut :#   1. Suppression des colonnes quasi-vides (> 40% NaN)
#   2. Imputation situation_familiale (mode)
#   3. Imputation loyer_mensuel (KNN k=5)
#   4. Winsorisation des outliers (IQR × 1.5)
#   5. Export du CSV nettoyé
# Note : on ne supprime PAS les colonnes sensibles ici car elles sont# nécessaires pour la base de données (nom, prenom, sexe, etc.)
# Le nettoyage éthique appartient au brief 2.
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import os

# Paramètres
FICHIER_SOURCE  = "data-all-684bf775c031b265646213-5-692db467bf949154256294.csv"
FICHIER_PROPRE  = "data_clean.csv"
SEUIL_COL_VIDE  = 0.40
SEUIL_IQR   = 1.5

# CHARGEMENTprint("=" * 65)
print("  NETTOYAGE DU CSV SOURCE")
print("=" * 65)

df = pd.read_csv(FICHIER_SOURCE)
print(f"\n✔  Dataset chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print(f"\n  NaN avant nettoyage :")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string())

# SUPPRESSION COLONNES QUASI-VIDES (> 40% NaN)print("\n" + "=" * 65)
print("  ÉTAPE 1 – SUPPRESSION COLONNES QUASI-VIDES")
print("=" * 65)

colonnes_a_supprimer = [col for col in df.columns
                        if df[col].isnull().mean() > SEUIL_COL_VIDE]

for col in colonnes_a_supprimer:
    print(f"\n  - {col} ({df[col].isnull().mean()*100:.1f}% NaN) → supprimée")

df = df.drop(columns=colonnes_a_supprimer)
print(f"\n✔  Dimensions restantes : {df.shape}")

# IMPUTATION SITUATION FAMILIALE (MODE)print("\n" + "=" * 65)
print("  ÉTAPE 2 – IMPUTATION SITUATION FAMILIALE")
print("=" * 65)

mode_situation = df["situation_familiale"].mode()[0]
df["situation_familiale"] = df["situation_familiale"].fillna(mode_situation)
print(f"\n✔  situation_familiale imputée avec le mode : '{mode_situation}'")

# IMPUTATION LOYER MENSUEL (KNN)print("\n" + "=" * 65)
print("  ÉTAPE 3 – IMPUTATION LOYER MENSUEL (KNN k=5)")
print("=" * 65)

# On isole les colonnes numériques pour le KNN
colonnes_num = df.select_dtypes(include=np.number).columns.tolist()
print(f"\n  Colonnes numériques utilisées pour KNN : {colonnes_num}")

imputer = KNNImputer(n_neighbors=5)
df[colonnes_num] = imputer.fit_transform(df[colonnes_num])
print(f"\n✔  loyer_mensuel imputé par KNN (k=5)")
print(f"  NaN restants : {df.isnull().sum().sum()}")

# WINSORISATION DES OUTLIERSprint("\n" + "=" * 65)
print("  ÉTAPE 4 – WINSORISATION DES OUTLIERS (IQR × 1.5)")
print("=" * 65)

colonnes_a_clipper = ["revenu_estime_mois", "loyer_mensuel", "montant_pret"]

for col in colonnes_a_clipper:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    borne_basse = Q1 - SEUIL_IQR * IQR
    borne_haute = Q3 + SEUIL_IQR * IQR
    nb_avant = ((df[col] < borne_basse) | (df[col] > borne_haute)).sum()
    df[col] = df[col].clip(lower=borne_basse, upper=borne_haute)
    print(f"\n  {col} : {nb_avant} valeurs winsorisées [{borne_basse:.2f} ; {borne_haute:.2f}]")

# EXPORT
print("\n" + "=" * 65)
print("  ÉTAPE 5 – EXPORT")
print("=" * 65)

df.to_csv(FICHIER_PROPRE, index=False)

print(f"""
  ┌─────────────────────────────────────────────────────┐
  │ Dataset nettoyé exporté : {FICHIER_PROPRE:<27}│
  │ Lignes    : {df.shape[0]:<42}│
  │ Colonnes  : {df.shape[1]:<42}│
  │ NaN total : {df.isnull().sum().sum():<42}│
  └─────────────────────────────────────────────────────┘
""")
print("  Nettoyage terminé ✅")
print(f"  Tu peux maintenant lancer : python3 scripts/import_data.py")