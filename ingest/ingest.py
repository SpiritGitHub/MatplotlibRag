"""
Étape 1 du projet RAG : ingestion "à la main".

Ce script :
1. Charge tous les fichiers .md de data/
2. Les découpe en chunks (avec overlap)
3. Génère un embedding pour chaque chunk (sentence-transformers, local)
4. Sauvegarde le tout (texte + source + vecteur) dans un fichier .npz

Lance-le une seule fois (ou à chaque fois que data/ change) :
    python3 ingest/ingest.py
"""

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUT_FILE = ROOT_DIR / "index.npz"

CHUNK_SIZE = 500      # taille approx d'un chunk, en mots
CHUNK_OVERLAP = 80    # chevauchement entre deux chunks consécutifs, en mots

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # petit, rapide, gratuit, local


def load_documents(data_dir: Path):
    """Charge tous les .md du dossier, retourne une liste de (texte, source)."""
    docs = []
    for file in sorted(data_dir.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        docs.append((text, file.name))
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int):
    """Découpe un texte en chunks de ~chunk_size mots, avec overlap.
    Découpage simple par mots (pas de tokenizer, suffisant pour débuter).
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap  # on recule pour créer l'overlap
    return chunks


def build_index():
    print(f"Chargement des documents depuis {DATA_DIR}...")
    docs = load_documents(DATA_DIR)
    print(f"{len(docs)} documents chargés.")

    all_chunks = []       # texte de chaque chunk
    all_sources = []      # nom du fichier source de chaque chunk

    for text, source in docs:
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        all_chunks.extend(chunks)
        all_sources.extend([source] * len(chunks))

    print(f"{len(all_chunks)} chunks créés (taille cible: {CHUNK_SIZE} mots, overlap: {CHUNK_OVERLAP}).")

    print(f"Chargement du modèle d'embedding '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Génération des embeddings...")
    embeddings = model.encode(
        all_chunks,
        show_progress_bar=True,
        normalize_embeddings=True,  # important : permet d'utiliser le dot product comme similarité cosinus
    )

    np.savez(
        OUT_FILE,
        chunks=np.array(all_chunks, dtype=object),
        sources=np.array(all_sources, dtype=object),
        embeddings=embeddings,
    )
    print(f"Index sauvegardé dans {OUT_FILE} ({embeddings.shape[0]} vecteurs de dimension {embeddings.shape[1]}).")


if __name__ == "__main__":
    build_index()
