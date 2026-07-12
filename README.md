# Matplotlib RAG

Assistant RAG local sur la documentation Matplotlib.

Ce projet sert à poser des questions en langage naturel sur Matplotlib et à obtenir une réponse basée sur la documentation officielle, sans chercher sur Internet.

## Ce que fait le projet

- récupère et nettoie des guides Matplotlib en Markdown dans `data/`
- découpe les documents en chunks pour l’indexation
- calcule des embeddings locaux avec `sentence-transformers`
- stocke les données dans deux formats possibles : `index.npz` ou `chroma_db/`
- récupère les passages les plus pertinents selon la question
- envoie le contexte utile à Ollama pour générer une réponse
- affiche le tout dans une interface Streamlit dans `app.py`

## Ce qui a déjà été fait

- création du corpus Markdown dans `data/`
- scripts d’ingestion dans `ingest/`
- scripts de recherche dans `query/`
- ajout d’une interface web Streamlit
- ajout d’une version hybride de recherche avec BM25 + vecteurs
- ajout d’un `README.md` et d’un `.gitignore` pour préparer la mise sur GitHub

## Structure

- `ingest/` : scripts d'ingestion du corpus et génération de l'index
- `query/` : scripts d'interrogation du corpus
- `data/` : corpus Markdown déjà préparé
- `app.py` : interface Streamlit
- `eval.py` : petit script d’évaluation locale
- `matplotlib/` : dépôt source de la documentation Matplotlib utilisé pour préparer les docs

## Installation

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Préparation des index

Ingestion simple :

```powershell
python ingest\ingest.py
```

Ingestion Chroma :

```powershell
python ingest\ingest_chroma.py
```

## Lancer l'app

```powershell
streamlit run app.py
```

## Comment ça marche

1. Tu lances un script d’ingestion pour transformer les documents en index exploitable.
2. Une question arrive dans l’interface ou en ligne de commande.
3. Le système récupère les passages les plus pertinents de la doc.
4. Ollama reçoit uniquement ce contexte et génère la réponse.
5. L’interface peut aussi afficher les sources et, dans certains cas, des blocs de code Matplotlib.

## Notes GitHub

- Les artefacts générés `index.npz` et `chroma_db/` sont ignorés par Git.
- Le dossier `venv/` n'est pas à pousser.
