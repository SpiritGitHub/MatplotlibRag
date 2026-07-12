"""
Étape 6 du projet RAG : évaluation.

Deux métriques simples :
1. Retrieval recall@5 : le bon fichier source est-il dans le top-5 récupéré ?
2. Answer correctness (approximatif) : la réponse générée contient-elle
   la chaîne attendue (insensible à la casse) ?

C'est une évaluation "maison" volontairement simple pour bien comprendre
le principe avant de passer à un outil comme RAGAS (voir note en bas).

Lance-le avec :
    python3 eval.py
"""

import json
from pathlib import Path
from query.query_hybrid import HybridRetriever, ask_ollama, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

EVAL_FILE = Path(__file__).parent / "eval_questions.json"
TOP_K_RECALL = 5  # pour la métrique de recall


def load_eval_set():
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


def run_evaluation():
    retriever = HybridRetriever(CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL)
    eval_set = load_eval_set()

    recall_hits = 0
    answer_hits = 0
    details = []

    for i, item in enumerate(eval_set, 1):
        question = item["question"]
        expected_answer = item["reponse_attendue"].lower()
        expected_source = item["source_attendue"]

        # --- Recall : le bon chunk source est-il dans le top-5 ? ---
        retrieved = retriever.search_hybrid(question, top_k_final=TOP_K_RECALL)
        retrieved_sources = [c["source"] for c in retrieved]
        source_found = expected_source in retrieved_sources
        if source_found:
            recall_hits += 1

        # --- Réponse générée : contient-elle la bonne info ? ---
        # on réduit à 3 chunks pour la génération, comme en usage normal
        top3 = retrieved[:3]
        answer = ask_ollama(question, top3)
        answer_found = expected_answer in answer.lower()
        if answer_found:
            answer_hits += 1

        status_recall = "OK" if source_found else "MANQUE"
        status_answer = "OK" if answer_found else "MANQUE"
        print(f"[{i:02d}] recall={status_recall:6} answer={status_answer:6} | {question}")
        if not source_found:
            print(f"      -> attendu: {expected_source} | trouvé: {retrieved_sources}")
        if not answer_found:
            print(f"      -> attendu dans la réponse: '{item['reponse_attendue']}'")
            print(f"      -> réponse obtenue: {answer[:150]}...")

        details.append({
            "question": question,
            "source_found": source_found,
            "answer_found": answer_found,
            "retrieved_sources": retrieved_sources,
            "generated_answer": answer,
        })

    n = len(eval_set)
    print("\n=== Résultats ===")
    print(f"Recall@{TOP_K_RECALL} (bon chunk récupéré) : {recall_hits}/{n} ({100 * recall_hits / n:.0f}%)")
    print(f"Answer correctness (approximatif)  : {answer_hits}/{n} ({100 * answer_hits / n:.0f}%)")

    return details


if __name__ == "__main__":
    run_evaluation()
    