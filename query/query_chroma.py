"""
Étape 2 du projet RAG (suite) : interrogation avec ChromaDB.

Différence avec query.py :
- La recherche par similarité est déléguée à Chroma (collection.query)
  au lieu d'un calcul numpy manuel.
- On peut filtrer par métadonnées avec `where={"source": "..."}`.

Lance-le avec :
    python3 query/query_chroma.py
"""

from pathlib import Path

import chromadb
import requests
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "matplotlib_docs"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

SYSTEM_PROMPT = """Tu es un assistant expert de la librairie Python matplotlib.
Réponds à la question de l'utilisateur UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne contient pas la réponse, dis-le clairement plutôt que d'inventer.
Donne des exemples de code quand c'est pertinent."""


def retrieve(question: str, embed_model, collection, top_k: int):
    q_embedding = embed_model.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=q_embedding,
        n_results=top_k,
        # exemple de filtrage par métadonnées (décommente pour tester) :
        # where={"source": "legend_guide.md"},
    )
    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        retrieved.append({
            "text": doc,
            "source": meta["source"],
            "score": 1 - dist,  # Chroma retourne une distance, on la convertit en score de similarité
        })
    return retrieved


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
    print("Connexion à ChromaDB...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    print(f"Chargement du modèle d'embedding '{EMBEDDING_MODEL}'...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"Collection chargée : {collection.count()} chunks disponibles.")
    print("Pose ta question sur matplotlib (ou 'quit' pour sortir).\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        retrieved = retrieve(question, embed_model, collection, TOP_K)

        print("\n--- Chunks récupérés ---")
        for c in retrieved:
            print(f"  [{c['score']:.3f}] {c['source']}")

        print("\n--- Réponse (Ollama réfléchit...) ---")
        answer = ask_ollama(question, retrieved)
        print(answer)
        print()


if __name__ == "__main__":
    main()
