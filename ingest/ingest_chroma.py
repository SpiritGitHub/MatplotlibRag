"""
Étape 2 du projet RAG : ingestion avec ChromaDB (base vectorielle persistante).

Différence avec ingest.py :
- Au lieu de sauvegarder les vecteurs dans un .npz, on les insère dans
  une collection Chroma persistée sur disque.
- On garde le contrôle total sur l'embedding (sentence-transformers),
  Chroma ne fait que l'indexation et la recherche.

Lance-le avec :
    python3 ingest/ingest_chroma.py
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CHROMA_DIR = ROOT_DIR / "chroma_db"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "matplotlib_docs"


def load_documents(data_dir: Path):
    docs = []
    for file in sorted(data_dir.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        docs.append((text, file.name))
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int):
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def build_index():
    print(f"Chargement des documents depuis {DATA_DIR}...")
    docs = load_documents(DATA_DIR)
    print(f"{len(docs)} documents chargés.")

    all_chunks, all_sources, all_ids = [], [], []
    for doc_idx, (text, source) in enumerate(docs):
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_sources.append(source)
            all_ids.append(f"{doc_idx}-{chunk_idx}")  # id unique requis par Chroma

    print(f"{len(all_chunks)} chunks créés.")

    print(f"Chargement du modèle d'embedding '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Génération des embeddings...")
    embeddings = model.encode(
        all_chunks,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()  # Chroma attend des listes Python, pas des arrays numpy

    print("Connexion à ChromaDB (persistant sur disque)...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # On repart propre à chaque ingestion pour éviter les doublons
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # métrique de similarité utilisée
    )

    print("Insertion dans Chroma...")
    # Chroma limite la taille des batchs, on insère par lots de 500
    batch_size = 500
    for i in range(0, len(all_chunks), batch_size):
        collection.add(
            ids=all_ids[i:i + batch_size],
            documents=all_chunks[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=[{"source": s} for s in all_sources[i:i + batch_size]],
        )

    print(f"Terminé : {collection.count()} chunks indexés dans la collection '{COLLECTION_NAME}'.")
    print(f"Base persistée dans {CHROMA_DIR}/")


if __name__ == "__main__":
    build_index()
