"""
Étape 3 du projet RAG : recherche hybride (BM25 + vecteurs), fusionnée par RRF.

Principe :
- BM25 = recherche par mots-clés exacts (idéal pour "plt.subplots", "ax.set_xlim")
- Vecteurs = recherche sémantique (idéal pour "comment afficher plusieurs graphiques")
- Reciprocal Rank Fusion (RRF) combine les deux classements sans avoir besoin
  de normaliser des scores qui ne sont pas sur la même échelle.

Lance-le avec :
    python3 query/query_hybrid.py
"""

from pathlib import Path
import re

import chromadb
import requests
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "matplotlib_docs"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

TOP_K_FINAL = 3        # nombre de chunks gardés après fusion
TOP_K_PER_METHOD = 10  # nombre de résultats à récupérer par méthode avant fusion
RRF_K = 60             # constante standard de la formule RRF

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

SYSTEM_PROMPT = """Tu es un assistant expert de la librairie Python matplotlib.
Réponds à la question de l'utilisateur UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne contient pas la réponse, dis-le clairement plutôt que d'inventer.
Donne des exemples de code quand c'est pertinent."""


def tokenize(text: str):
    """Tokenisation simple : minuscules + découpage sur tout ce qui n'est pas
    alphanumérique. On garde les points pour les noms comme 'plt.subplots'."""
    return re.findall(r"[a-z0-9_.]+", text.lower())


class HybridRetriever:
    def __init__(self, chroma_dir, collection_name, embedding_model):
        print("Connexion à ChromaDB...")
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(collection_name)

        print(f"Chargement du modèle d'embedding '{embedding_model}'...")
        self.embed_model = SentenceTransformer(embedding_model)

        print("Construction de l'index BM25 (en mémoire, à partir de Chroma)...")
        all_data = self.collection.get(include=["documents", "metadatas"])
        self.ids = all_data["ids"]
        self.documents = all_data["documents"]
        self.metadatas = all_data["metadatas"]

        tokenized_corpus = [tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # id -> index, pratique pour retrouver un chunk après le classement BM25
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}

        print(f"Prêt : {len(self.documents)} chunks indexés (vecteurs + BM25).")

    def search_vector(self, question: str, top_k: int):
        q_embedding = self.embed_model.encode([question], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=q_embedding, n_results=top_k)
        return results["ids"][0]  # liste d'ids, classée par pertinence

    def search_bm25(self, question: str, top_k: int):
        tokenized_query = tokenize(question)
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.ids[i] for i in ranked_indices]

    def search_hybrid(self, question: str, top_k_final: int = TOP_K_FINAL):
        vector_ids = self.search_vector(question, TOP_K_PER_METHOD)
        bm25_ids = self.search_bm25(question, TOP_K_PER_METHOD)

        # --- Reciprocal Rank Fusion ---
        # score_rrf(doc) = somme sur chaque méthode de 1 / (k + rang_du_doc_dans_cette_méthode)
        rrf_scores = {}
        for rank, doc_id in enumerate(vector_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank)
        for rank, doc_id in enumerate(bm25_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (RRF_K + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:top_k_final]

        results = []
        for doc_id in ranked_ids:
            idx = self.id_to_idx[doc_id]
            results.append({
                "text": self.documents[idx],
                "source": self.metadatas[idx]["source"],
                "score": rrf_scores[doc_id],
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
    retriever = HybridRetriever(CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL)
    print("Pose ta question sur matplotlib (ou 'quit' pour sortir).\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        retrieved = retriever.search_hybrid(question)

        print("\n--- Chunks récupérés (hybride BM25 + vecteurs) ---")
        for c in retrieved:
            print(f"  [{c['score']:.4f}] {c['source']}")

        print("\n--- Réponse (Ollama réfléchit...) ---")
        answer = ask_ollama(question, retrieved)
        print(answer)
        print()


if __name__ == "__main__":
    main()
