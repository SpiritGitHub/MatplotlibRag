"""
Étape 1 du projet RAG (suite) : interrogation "à la main" — version 100% gratuite avec Ollama.

Prérequis :
1. Installer Ollama : https://ollama.com
2. Télécharger un modèle :  ollama pull llama3.2
3. Ollama doit tourner en arrière-plan (il démarre automatiquement après installation,
   sinon lance-le avec la commande `ollama serve`)

Lance ce script avec :
    python3 query/query.py
"""

from pathlib import Path

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
INDEX_FILE = ROOT_DIR / "index.npz"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # doit être le même modèle que dans ingest.py
TOP_K = 4

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"  # doit correspondre au modèle téléchargé avec `ollama pull`

SYSTEM_PROMPT = """Tu es un assistant expert de la librairie Python matplotlib.
Réponds à la question de l'utilisateur UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne contient pas la réponse, dis-le clairement plutôt que d'inventer.
Donne des exemples de code quand c'est pertinent."""


def load_index():
    data = np.load(INDEX_FILE, allow_pickle=True)
    return data["chunks"], data["sources"], data["embeddings"]


def retrieve(question: str, model, chunks, sources, embeddings, top_k: int):
    """Embed la question et retourne les top_k chunks les plus proches
    (similarité cosinus, via dot product car les vecteurs sont normalisés)."""
    q_embedding = model.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ q_embedding
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in top_indices:
        results.append({
            "text": chunks[i],
            "source": sources[i],
            "score": float(scores[i]),
        })
    return results


def build_prompt(question: str, retrieved_chunks: list):
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks
    )
    return f"""{SYSTEM_PROMPT}

Contexte :
{context}

Question : {question}

Réponse :"""


def ask_ollama(question: str, retrieved_chunks: list):
    prompt = build_prompt(question, retrieved_chunks)
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 8192, "temperature": 0.2},
        },
    )
    response.raise_for_status()
    return response.json()["response"]


def main():
    print("Chargement de l'index et du modèle d'embedding...")
    chunks, sources, embeddings = load_index()
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"Index chargé : {len(chunks)} chunks disponibles.")
    print("Pose ta question sur matplotlib (ou 'quit' pour sortir).\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        retrieved = retrieve(question, embed_model, chunks, sources, embeddings, TOP_K)

        print("\n--- Chunks récupérés ---")
        for c in retrieved:
            print(f"  [{c['score']:.3f}] {c['source']}")

        print("\n--- Réponse (Ollama réfléchit...) ---")
        answer = ask_ollama(question, retrieved)
        print(answer)
        print()


if __name__ == "__main__":
    main()
