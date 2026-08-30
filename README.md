# Bearing Insight V3

Application Flask de demonstration pour un POC de maintenance predictive
vibratoire. Le service analyse un signal CSV ou MAT, applique le modele Random
Forest V3 exporte et restitue une classe CWRU avec des scores non calibres.

## URL publique

A renseigner apres deploiement Render :

```text
https://...
```

## Perimetre

Ce depot contient uniquement l'application publique :

- interface Flask ;
- traitement de signal partage ;
- modele V3 exporte ;
- configuration Docker et Render.

Il ne contient pas les donnees CWRU completes, les datasets reconstruits, la base
PostgreSQL, les notebooks, les rapports de modelisation, le dossier ecrit ou la
presentation.

## Lancement local

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt
$env:FLASK_SECRET_KEY="une-valeur-longue-et-secrete"
python -m src.app.web
```

Ouvrir ensuite :

```text
http://127.0.0.1:8000
```

## Docker

```powershell
docker build -t bearing-insight-v3 .
docker run --rm -p 10000:10000 -e FLASK_SECRET_KEY="une-valeur-longue-et-secrete" bearing-insight-v3
```

Ouvrir ensuite :

```text
http://127.0.0.1:10000
```

## Render

1. Creer un depot GitHub a partir de ce dossier.
2. Creer un `Web Service` Render.
3. Connecter le depot GitHub.
4. Laisser Render lire `render.yaml`.
5. Renseigner la variable secrete `FLASK_SECRET_KEY`.
6. Lancer le deploiement.

Render fournit une URL HTTPS publique de type :

```text
https://bearing-insight-jeremy-hayotte.onrender.com
```

## Routes

- `GET /` : formulaire CSV/MAT ;
- `GET /about` : informations sur le modele V3 ;
- `POST /predict` : prediction HTML ;
- `POST /api/v1/predict` : prediction JSON ;
- `GET /health` : etat du service.

## Identifiants

Aucun identifiant de test n'est requis. L'application ne comporte ni compte
utilisateur, ni authentification, ni back-office.

## Base SQL

L'application publique ne se connecte pas a PostgreSQL. La base SQL concerne la
chaine de construction du dataset dans le projet complet. Le dump SQL doit etre
fourni separement dans le ZIP de rendu si demande.
