"""
Étape 7 du projet RAG : interface Streamlit.
Lance avec : streamlit run app.py
"""

import re
import io
import json
import queue
import threading
import contextlib

import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

from query.query_hybrid import HybridRetriever, build_prompt, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

# ----------------------------------------------------------------------------
# Détection de small talk (salutations, remerciements, etc.)
# ----------------------------------------------------------------------------
GREETING_PATTERNS = {
    r"^(bonjour|salut|coucou|hello|hey|yo|bonsoir)[\s!.,]*$": "Bonjour ! 👋 Je suis ton assistant matplotlib. Pose-moi une question sur la librairie (légendes, subplots, couleurs, animations...) et je te réponds en m'appuyant sur la documentation officielle.",
    r"^(merci|thanks|thank you|top|super|cool)[\s!.,]*$": "Avec plaisir ! N'hésite pas si tu as d'autres questions sur matplotlib. 📊",
    r"^(ça va|ca va|comment ça va|comment vas.tu)[\s?!.,]*$": "Ça va bien, merci ! Je suis prêt à t'aider sur matplotlib — qu'est-ce que tu veux savoir ?",
    r"^(au revoir|bye|à bientôt|a bientot)[\s!.,]*$": "À bientôt ! 👋",
    r"^(qui es.tu|c'est quoi ce site|tu fais quoi)[\s?!.,]*$": "Je suis un assistant qui répond à tes questions sur matplotlib en s'appuyant uniquement sur sa documentation officielle indexée localement (RAG). Pose-moi une question technique pour commencer !",
}


def match_small_talk(question: str):
    """Retourne une réponse toute faite si la question est du small talk,
    sinon None (dans ce cas on passe par le pipeline RAG normal)."""
    q_clean = question.strip().lower()
    for pattern, response in GREETING_PATTERNS.items():
        if re.match(pattern, q_clean):
            return response
    return None


# ----------------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Matplotlib RAG Assistant", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Chargement de l'index et des modèles...")
def load_retriever():
    return HybridRetriever(CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL)


def ollama_worker(question, retrieved_chunks, out_queue, stop_event):
    prompt = build_prompt(question, retrieved_chunks)
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": True,
                "options": {"num_ctx": 4096, "num_predict": 400, "temperature": 0.2},
                "keep_alive": "30m",
            },
            stream=True,
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if stop_event.is_set():
                response.close()
                break
            if line:
                chunk = json.loads(line)
                out_queue.put(chunk.get("response", ""))
    except Exception as e:
        out_queue.put(f"\n\n⚠️ Erreur : {e}")
    finally:
        out_queue.put(None)


def extract_python_blocks(text):
    pattern = r"```python\n(.*?)```"
    parts = []
    last_end = 0
    for match in re.finditer(pattern, text, flags=re.DOTALL):
        if match.start() > last_end:
            parts.append(("text", text[last_end:match.start()]))
        parts.append(("code", match.group(1).strip()))
        last_end = match.end()
    if last_end < len(text):
        parts.append(("text", text[last_end:]))
    return parts


def try_render_matplotlib_code(code):
    plt.close("all")
    exec_globals = {"plt": plt, "matplotlib": matplotlib, "__builtins__": __builtins__}
    try:
        import numpy as np
        exec_globals["np"] = np
    except ImportError:
        pass
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, exec_globals)
        fig = plt.gcf()
        if fig.get_axes():
            return fig, None
        return None, "Le code s'est exécuté mais n'a produit aucun graphique."
    except Exception as e:
        return None, f"Impossible d'exécuter ce code : {e}"


def render_answer(answer_text):
    parts = extract_python_blocks(answer_text)
    for kind, content in parts:
        if kind == "text":
            if content.strip():
                st.markdown(content)
        else:
            col_code, col_plot = st.columns([1, 1])
            with col_code:
                st.code(content, language="python")
            with col_plot:
                fig, error = try_render_matplotlib_code(content)
                if fig is not None:
                    st.pyplot(fig, use_container_width=True)
                else:
                    st.info(f"Aperçu non disponible — {error}")


# ----------------------------------------------------------------------------
# Fragment : gère à la fois l'affichage du streaming ET le bouton Stop,
# le bouton doit être créé DANS le fragment pour ne pas planter.
# ----------------------------------------------------------------------------
@st.fragment(run_every=0.1)
def generation_fragment():
    if not st.session_state.get("generating"):
        return

    if st.button("⏹ Stop", key=f"stop_btn_{st.session_state.gen_id}"):
        st.session_state.stop_event.set()

    text_placeholder = st.session_state.text_placeholder
    q = st.session_state.gen_queue
    done = False
    new_tokens = False

    while True:
        try:
            token = q.get_nowait()
        except queue.Empty:
            break
        if token is None:
            done = True
            break
        st.session_state.full_answer += token
        new_tokens = True

    if new_tokens and not st.session_state.first_token_received:
        st.session_state.first_token_received = True
        st.session_state.status_placeholder.update(label="✅ Recherche terminée", state="complete")

    if new_tokens or done:
        cursor = "" if done else "▌"
        text_placeholder.markdown(st.session_state.full_answer + cursor)

    if done:
        st.session_state.generating = False
        text_placeholder.empty()

        render_answer(st.session_state.full_answer)
        if st.session_state.show_sources_snapshot and st.session_state.retrieved_snapshot:
            with st.expander("📚 Sources utilisées"):
                for s in st.session_state.retrieved_snapshot:
                    score_txt = f" — score: {s['score']:.4f}" if st.session_state.show_scores_snapshot else ""
                    st.markdown(f"- `{s['source']}`{score_txt}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": st.session_state.full_answer,
            "sources": st.session_state.retrieved_snapshot,
        })
        st.rerun()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 Réglages")
    top_k = st.slider("Nombre de chunks récupérés (top-k)", min_value=1, max_value=8, value=3)
    show_sources = st.toggle("Afficher les sources utilisées", value=True)
    show_scores = st.toggle("Afficher les scores de pertinence", value=False)
    st.divider()
    st.caption("**Modèle d'embedding**")
    st.code(EMBEDDING_MODEL, language=None)
    st.caption("**Modèle de génération**")
    st.code(OLLAMA_MODEL, language=None)
    st.divider()
    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------------------------------------------------------------------
# Interface principale
# ----------------------------------------------------------------------------
st.title("📊 Assistant Matplotlib (RAG)")
st.caption(
    "Pose une question sur matplotlib. Les réponses sont générées à partir "
    "de la documentation officielle indexée localement."
)

retriever = load_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "generating" not in st.session_state:
    st.session_state.generating = False
if "gen_id" not in st.session_state:
    st.session_state.gen_id = 0

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer(msg["content"])
            if show_sources and msg.get("sources"):
                with st.expander("📚 Sources utilisées"):
                    for s in msg["sources"]:
                        score_txt = f" — score: {s['score']:.4f}" if show_scores else ""
                        st.markdown(f"- `{s['source']}`{score_txt}")
        else:
            st.markdown(msg["content"])

question = st.chat_input(
    "Ex: comment ajouter une légende à un graphique ?",
    disabled=st.session_state.generating,
)

if question and not st.session_state.generating:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # --- Cas 1 : small talk -> réponse directe, pas de RAG ---
    small_talk_reply = match_small_talk(question)
    if small_talk_reply:
        with st.chat_message("assistant"):
            st.markdown(small_talk_reply)
        st.session_state.messages.append({
            "role": "assistant",
            "content": small_talk_reply,
            "sources": [],
        })

    # --- Cas 2 : question technique -> pipeline RAG normal ---
    else:
        with st.chat_message("assistant"):
            status = st.status("🔍 Recherche dans la documentation...", expanded=False)
            retrieved = retriever.search_hybrid(question, top_k_final=top_k)
            status.update(label="🤔 Réflexion en cours...", state="running")

            text_placeholder = st.empty()

            st.session_state.gen_id += 1
            st.session_state.gen_queue = queue.Queue()
            st.session_state.stop_event = threading.Event()
            st.session_state.full_answer = ""
            st.session_state.first_token_received = False
            st.session_state.generating = True
            st.session_state.status_placeholder = status
            st.session_state.text_placeholder = text_placeholder
            st.session_state.retrieved_snapshot = retrieved
            st.session_state.show_sources_snapshot = show_sources
            st.session_state.show_scores_snapshot = show_scores

            thread = threading.Thread(
                target=ollama_worker,
                args=(question, retrieved, st.session_state.gen_queue, st.session_state.stop_event),
                daemon=True,
            )
            thread.start()

if st.session_state.generating:
    generation_fragment()
    