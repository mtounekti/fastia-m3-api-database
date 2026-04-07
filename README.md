# 🗄️ M3 Brief 1 – API REST + Base de données + Modèle IA
### Projet FastIA – Exposition de données via API et prédiction par réseau de neurones

---

## 📋 Description du projet

FastIA souhaite rendre accessibles en interne les données nettoyées du module 2.
Ce projet crée la base de données relationnelle sous-jacente, l'interface d'accès via une API REST, et entraîne un modèle de réseau de neurones pour prédire le montant des prêts.

---

## 📁 Structure du projet

```
fastia-m3-api-database/
├── app/
│   ├── main.py                   # Point d'entrée FastAPI
│   ├── config/
│   │   └── database.py           # Configuration SQLAlchemy
│   ├── models/
│   │   ├── client.py             # Modèles ORM (Client, Profil, DonneeFinanciere)
│   │   └── schemas.py            # Schémas Pydantic
│   └── routes/
│       └── clients.py            # Routes API (GET, POST, DELETE)
├── scripts/
│   ├── create_db.py              # Création de la base de données
│   ├── import_data.py            # Import du CSV en base
│   └── train_model.py            # Entraînement du réseau de neurones
├── graphiques/
│   └── 09_loss_training.png      # Courbes loss training / validation
├── models/
│   └── modele_pret.pth           # Modèle PyTorch sauvegardé
├── requirements.txt
└── README.md
```

---

## 🗃️ Base de données

### Architecture Merise

```
clients (id, nom, prenom, age, sexe, taille, poids, sport_licence, smoker, nationalite_francaise, date_creation_compte)
    │
    ├── 1──1 profils (id, client_id, niveau_etude, region, situation_familiale)
    │
    └── 1──1 donnees_financieres (id, client_id, revenu_estime_mois, risque_personnel, loyer_mensuel, montant_pret...)
```

### Contraintes relationnelles
- Clés primaires auto-incrémentées sur chaque table
- Clés étrangères avec `CASCADE DELETE` sur `profils` et `donnees_financieres`
- Relation 1-to-1 entre `clients` et chacune des deux tables liées

---

## 🚀 Installation et déploiement

```bash
# 1. cloner le repo
git clone https://github.com/TON_USERNAME/fastia-m3-api-database.git
cd fastia-m3-api-database

# 2. réer et activer l'environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# 3. installer les dépendances
pip install -r requirements.txt

# 4. créer la base de données
python3 scripts/create_db.py

# 5. nettoyer le CSV source
python3 scripts/clean_data.py

# 6. importer les données nettoyées en base
python3 scripts/import_data.py

# 7. lancer l'API
uvicorn app.main:app --reload
```

---

## 🌐 API REST

Documentation Swagger disponible sur : **http://localhost:8000/docs**

### Routes disponibles

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/` | Accueil – vérifie que l'API est opérationnelle |
| `GET` | `/clients` | Liste paginée des clients (filtres : région, sexe) |
| `GET` | `/clients/stats` | Statistiques globales sur le dataset |
| `GET` | `/clients/{id}` | Détail complet d'un client |
| `POST` | `/clients` | Créer un nouveau client |
| `DELETE` | `/clients/{id}` | Supprimer un client (cascade) |

### Exemples d'utilisation

```bash
# Lister les 10 premiers clients
curl http://localhost:8000/clients

# filtrer par région
curl "http://localhost:8000/clients?region=Île-de-France&limit=5"

# stats globales
curl http://localhost:8000/clients/stats

# détails d'un client
curl http://localhost:8000/clients/1

# créer un client
curl -X POST http://localhost:8000/clients \
  -H "Content-Type: application/json" \
  -d '{"nom": "Dupont", "prenom": "Marie", "age": 35, "sexe": "F"}'

# supprimer un client
curl -X DELETE http://localhost:8000/clients/1
```

---

## 🧠 Modèle de réseau de neurones

### Objectif
Prédire le **montant du prêt** (`montant_pret`) à partir des 13 features disponibles en base.

### Architecture

```
Entrée (13) → Linear(128) → ReLU → Dropout(0.4)
            → Linear(64)  → ReLU → Dropout(0.3)
            → Linear(32)  → ReLU → Dropout(0.2)
            → Linear(1)
```

| Paramètre | Valeur |
|---|---|
| Paramètres totaux | 12 161 |
| Loss | MSELoss |
| Optimiseur | Adam (lr=0.001) |
| Batch size | 64 |
| Split train/test | 80% / 20% |
| Transformation target | log1p(montant_pret) |

### Expérimentations et optimisation

Plusieurs configurations ont été testées pour réduire l'overfitting :

| Config | Loss train | Loss val | Écart | Observation |
|---|---|---|---|---|
| Base – Dropout(0.3/0.2), 100 epochs | 0.2748 | 0.3916 | 0.1168 | Overfitting marqué |
| Dropout augmenté (0.4/0.3/0.2), 100 epochs | 0.3131 | 0.3879 | 0.0748 | Overfitting réduit |
| Dropout augmenté, 150 epochs | 0.3007 | 0.3870 | 0.0863 | Pas d'amélioration significative |
| log1p + Dropout base, 100 epochs | 0.2438 | 0.3664 | 0.1226 | Meilleure val loss mais overfitting |
| **log1p + Dropout augmenté, 100 epochs** | **0.2882** | **0.3656** | **0.0774** | ✅ **Meilleure config** |

### Configuration finale retenue

La meilleure configuration combine :
- **Transformation log1p** sur la target pour normaliser la distribution asymétrique de `montant_pret`
- **Dropout augmenté** (0.4 / 0.3 / 0.2) pour réduire l'overfitting

### Métriques finales (jeu de test)

| Métrique | Valeur | Note |
|---|---|---|
| MAE  | 0.64 | espace log (log1p) |
| RMSE | 0.99 | espace log (log1p) |
| R²   | 0.6592 | coefficient de détermination |

### Analyse des résultats

- La **loss de validation stagne autour de 0.36-0.37** malgré les optimisations. Cela s'explique principalement par la distribution très asymétrique de `montant_pret` (beaucoup de valeurs à 500€, quelques valeurs jusqu'à 60 000€) et par la faiblesse du signal de certaines features (`historique_credits` et `score_credit` avaient 53% de NaN).
- La transformation **log1p** a permis de réduire la val loss de 0.3916 à 0.3656.
- L'augmentation du **Dropout** a permis de réduire l'écart train/val de 0.1168 à 0.0774.
- Pistes d'amélioration futures : Early Stopping, données supplémentaires, feature engineering.

---

## ⚙️ Paramètres configurables

```python
# scripts/train_model.py
EPOCHS        = 100
BATCH_SIZE    = 64
LEARNING_RATE = 0.001
TEST_SIZE     = 0.2
```

---

## 🔗 Ressources

- [Documentation SQLAlchemy](https://docs.sqlalchemy.org/)
- [Documentation FastAPI](https://fastapi.tiangolo.com/)
- [Documentation PyTorch](https://pytorch.org/docs/)
- [Swagger UI](http://localhost:8000/docs) (après lancement de l'API)