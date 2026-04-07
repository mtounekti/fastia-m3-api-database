# Entraînement d'un réseau de neurones – Prédiction du montant du prêt

# Objectif : prédire le montant_pret (régression) à partir des features
#            disponibles dans la base de donnée
#
# architecture du réseau de neurones :
#   - Chargement des données depuis la base SQLite
#   - Préprocessing (encodage, imputation, scaling)
#   - Réseau de neurones PyTorch (3 couches cachées)
#   - Suivi de la loss training/validation
#   - Export du graphique et du modèle entraîné

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.database import SessionLocal
from app.models.client import Client, Profil, DonneeFinanciere

os.makedirs("graphiques", exist_ok=True)
os.makedirs("models",     exist_ok=True)

# paramètres d'entraînement
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
RANDOM_STATE = 42

# CHARGEMENT DES DONNÉES DEPUIS LA BASE
print("=" * 65)
print("  ÉTAPE 1 – CHARGEMENT DEPUIS LA BASE DE DONNÉES")
print("=" * 65)

db = SessionLocal()

# Jointure des 3 tables via SQLAlchemy
resultats = db.query(
    Client.age,
    Client.sexe,
    Client.taille,
    Client.poids,
    Client.sport_licence,
    Client.smoker,
    Client.nationalite_francaise,
    Profil.niveau_etude,
    Profil.region,
    Profil.situation_familiale,
    DonneeFinanciere.revenu_estime_mois,
    DonneeFinanciere.risque_personnel,
    DonneeFinanciere.loyer_mensuel,
    DonneeFinanciere.montant_pret,
).join(Profil, Client.id == Profil.client_id)\
 .join(DonneeFinanciere, Client.id == DonneeFinanciere.client_id)\
 .all()

db.close()

# conversion en DataFrame
colonnes = [
    "age", "sexe", "taille", "poids", "sport_licence", "smoker",
    "nationalite_francaise", "niveau_etude", "region",
    "situation_familiale", "revenu_estime_mois", "risque_personnel",
    "loyer_mensuel", "montant_pret"
]
df = pd.DataFrame(resultats, columns=colonnes)
print(f"\n✔  {len(df)} enregistrements chargés depuis la base")

# PRÉPROCESSING
print("\n" + "=" * 65)
print("  ÉTAPE 2 – PRÉPROCESSING")
print("=" * 65)

# encodage des variables booléennes
df["sport_licence"]         = df["sport_licence"].astype(int)
df["smoker"]                = df["smoker"].astype(int)
df["nationalite_francaise"] = df["nationalite_francaise"].astype(int)

# encodage des variables catégorielles 
df["sexe"] = (df["sexe"] == "H").astype(int)

# niveau_etude → ordinal
ordre_etude = ["aucun", "bac", "bac+2", "master", "doctorat"]
df["niveau_etude"] = df["niveau_etude"].map(
    {v: i for i, v in enumerate(ordre_etude)}
).fillna(0)

le_region = LabelEncoder()
df["region"] = le_region.fit_transform(df["region"].fillna("Inconnu"))

le_situation = LabelEncoder()
df["situation_familiale"] = le_situation.fit_transform(
    df["situation_familiale"].fillna("Inconnu")
)

print("\n  ✔  Encodage des variables catégorielles")

# imputation des valeurs manquantes
imputer = SimpleImputer(strategy="median")
df_imputed = pd.DataFrame(
    imputer.fit_transform(df),
    columns=df.columns
)
print("  ✔  Imputation des valeurs manquantes (médiane)")

# Séparation features / target
# Target : montant_pret (régression)
# On exclut montant_pret des features

# Transformation log pour normaliser la distribution asymétrique de montant_pret
df_imputed["montant_pret"] = np.log1p(df_imputed["montant_pret"])

X = df_imputed.drop(columns=["montant_pret"]).values
y = df_imputed["montant_pret"].values

print(f"  ✔  Features : {X.shape[1]} colonnes | Target : montant_pret")

# split train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"  ✔  Train : {len(X_train)} | Test : {len(X_test)}")

# Normalisation
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_scaled  = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

print("  ✔  Normalisation StandardScaler appliquée")

# ── 2.7 Conversion en tenseurs PyTorch
X_train_t = torch.FloatTensor(X_train)
X_test_t  = torch.FloatTensor(X_test)
y_train_t = torch.FloatTensor(y_train_scaled)
y_test_t  = torch.FloatTensor(y_test_scaled)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ARCHITECTURE DU RÉSEAU DE NEURONES
print("\n" + "=" * 65)
print("  ÉTAPE 3 – ARCHITECTURE DU RÉSEAU DE NEURONES")
print("=" * 65)

class ReseauPret(nn.Module):
    """
    Réseau de neurones pour la prédiction du montant du prêt.
    Architecture :
        Entrée (13) → Couche1 (128) → ReLU → Dropout(0.3)
                    → Couche2 (64)  → ReLU → Dropout(0.2)
                    → Couche3 (32)  → ReLU
                    → Sortie (1)
    """
    def __init__(self, nb_features: int):
        super(ReseauPret, self).__init__()

        self.reseau = nn.Sequential(
            # Couche 1
            nn.Linear(nb_features, 128),
            nn.ReLU(),
            nn.Dropout(0.4), # de 0.3 -> 0.4
            # Couche 2
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3), # de 0.2 -> 0.3
            # Couche 3
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2), # de 0.2 -> 0.3
            # Couche de sortie
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.reseau(x).squeeze(1)


# initialisation du modèle
nb_features = X_train.shape[1]
modele      = ReseauPret(nb_features)
critere     = nn.MSELoss()
optimiseur  = torch.optim.Adam(modele.parameters(), lr=LEARNING_RATE)

print(f"\n  Architecture : {nb_features} → 128 → 64 → 32 → 1")
print(f"  Paramètres   : {sum(p.numel() for p in modele.parameters()):,}")
print(f"  Loss         : MSELoss")
print(f"  Optimiseur   : Adam (lr={LEARNING_RATE})")
print(f"  Epochs       : {EPOCHS} | Batch size : {BATCH_SIZE}")


# ENTRAÎNEMENT
print("\n" + "=" * 65)
print("  ÉTAPE 4 – ENTRAÎNEMENT")
print("=" * 65)

historique_train = []
historique_val   = []

for epoch in range(EPOCHS):
    # mode entraînement
    modele.train()
    loss_train_epoch = 0.0

    for X_batch, y_batch in train_loader:
        optimiseur.zero_grad()
        predictions = modele(X_batch)
        loss        = critere(predictions, y_batch)
        loss.backward()
        optimiseur.step()
        loss_train_epoch += loss.item() * len(X_batch)

    loss_train_epoch /= len(X_train)

    # mode évaluation
    modele.eval()
    with torch.no_grad():
        pred_val = modele(X_test_t)
        loss_val = critere(pred_val, y_test_t).item()

    historique_train.append(loss_train_epoch)
    historique_val.append(loss_val)

    # affichage toutes les 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch [{epoch+1:3d}/{EPOCHS}] "
              f"| Loss train : {loss_train_epoch:.4f} "
              f"| Loss val : {loss_val:.4f}")

# SECTION 5 – evaluation
print("\n" + "=" * 65)
print("  ÉTAPE 5 – ÉVALUATION")
print("=" * 65)

modele.eval()
with torch.no_grad():
    pred_test = modele(X_test_t).numpy()

# Dénormalisation pour les métriques en euros
pred_euros  = scaler_y.inverse_transform(pred_test.reshape(-1, 1)).flatten()
reel_euros  = y_test

mae  = np.mean(np.abs(pred_euros - reel_euros))
rmse = np.sqrt(np.mean((pred_euros - reel_euros) ** 2))
r2   = 1 - np.sum((reel_euros - pred_euros)**2) / np.sum((reel_euros - np.mean(reel_euros))**2)

print(f"\n  Métriques sur le jeu de test :")
print(f"  ┌───────────────────────────────────────┐")
print(f"  │ MAE  (erreur absolue moyenne) : {mae:>8.2f} € │")
print(f"  │ RMSE (écart quadratique)      : {rmse:>8.2f} € │")
print(f"  │ R²   (coefficient déterm.)    : {r2:>8.4f}   │")
print(f"  └───────────────────────────────────────┘")

# SECTION 6 – GRAPHIQUE LOSS TRAINING / VALIDATION
print("\n" + "=" * 65)
print("  ÉTAPE 6 – GRAPHIQUE")
print("=" * 65)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Réseau de neurones – Prédiction du montant du prêt",
             fontsize=13, fontweight="bold")

# Courbes de loss
ax1 = axes[0]
ax1.plot(historique_train, label="Loss Training", color="#E07B54", linewidth=2)
ax1.plot(historique_val,   label="Loss Validation", color="#5B8DB8",
         linewidth=2, linestyle="--")
ax1.set_title("Courbes de Loss (MSE)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# annotation de la loss finale
ax1.annotate(f"Val final\n{historique_val[-1]:.4f}",
             xy=(EPOCHS-1, historique_val[-1]),
             xytext=(EPOCHS-20, historique_val[-1] + 0.05),
             arrowprops=dict(arrowstyle="->", color="gray"),
             fontsize=9)

# prédictions vs réalité
ax2 = axes[1]
ax2.scatter(reel_euros[:500], pred_euros[:500],
            alpha=0.4, color="#5B8DB8", s=15, label="Prédictions")
max_val = max(reel_euros.max(), pred_euros.max())
ax2.plot([0, max_val], [0, max_val], color="red",
         linestyle="--", linewidth=1.5, label="Prédiction parfaite")
ax2.set_title(f"Prédictions vs Réalité\nR² = {r2:.4f}", fontsize=11, fontweight="bold")
ax2.set_xlabel("Montant réel (€)")
ax2.set_ylabel("Montant prédit (€)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graphiques/09_loss_training.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✔  Graphique sauvegardé : graphiques/09_loss_training.png")

# sauvegarde du modèle PyTorch dans un fichier.pth
torch.save(modele.state_dict(), "models/modele_pret.pth")
print("✔  Modèle sauvegardé : models/modele_pret.pth")

print(f"""
  ┌───────────────────────────────────────────────────────────┐
  │  ENTRAÎNEMENT TERMINÉ ✅                                  │
  │  MAE  : {mae:>8.2f} €                                      │
  │  RMSE : {rmse:>8.2f} €                                      │
  │  R²   : {r2:>8.4f}                                        │
  └───────────────────────────────────────────────────────────┘
""")