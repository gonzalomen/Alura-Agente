"""
app.py — Interfaz Streamlit para el Agente RAG de BimBam Buy
"""

import streamlit as st
from core.rag_engine import RAGEngine

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Agente BimBam Buy",
    page_icon="🛍️",
    layout="centered",
)

# ── Estilos ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fondo general suave */
    .stApp { background-color: #f4f6fb; }

    /* Área del chat: fondo blanco */
    [data-testid="stChatMessageContent"] {
        background-color: #ffffff !important;
        color: #1a1a2e !important;
        border-radius: 12px;
        padding: 12px 16px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }

    /* Burbuja del asistente: fondo blanco con borde púrpura suave */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
        border-left: 4px solid #6c63ff;
        background-color: #ffffff !important;
    }

    /* Burbuja del usuario: fondo teal muy suave */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        border-left: 4px solid #48c9b0;
        background-color: #f0fdf9 !important;
    }

    /* Texto del chat siempre oscuro y legible */
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li,
    [data-testid="stChatMessageContent"] span {
        color: #1a1a2e !important;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    /* Título degradado */
    .main-title {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(135deg, #6c63ff, #48c9b0);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    /* Subtítulo */
    .subtitle { color: #5a6075; font-size: 0.95rem; margin-top: 4px; }

    /* Caja de fuentes del documento */
    .source-box {
        background: #f0f1f8; border-left: 3px solid #6c63ff;
        border-radius: 6px; padding: 10px 14px;
        font-size: 0.8rem; color: #3a3d5c; margin-top: 6px;
    }

    /* Badge de relevancia */
    .badge {
        background: #6c63ff22; color: #5249cc;
        border-radius: 20px; padding: 2px 10px;
        font-size: 0.75rem; font-weight: 600;
    }

    /* Input del chat */
    [data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        color: #1a1a2e !important;
        border: 1.5px solid #d0d3e8 !important;
        border-radius: 12px !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #eef0f8 !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] span {
        color: #2d2f45 !important;
    }

    /* Divider más suave */
    hr { border-color: #d8daea !important; }

    /* Ocultar menú y header de Streamlit */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🛍️ Agente BimBam Buy</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Consulta la Política de Reembolsos y Devoluciones en lenguaje natural</p>', unsafe_allow_html=True)
st.divider()

# ── Cargar el motor RAG (con caché para no re-indexar en cada recarga) ────────
@st.cache_resource(show_spinner="⚙️ Inicializando agente (solo la primera vez)...")
def load_engine():
    return RAGEngine()

engine = load_engine()

# ── Historial de conversación ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "¡Hola! Soy el asistente de BimBam Buy 👋\nPuedes preguntarme sobre la **Política de Reembolsos y Devoluciones**.\n\nEjemplos:\n- *¿Cuántos días tengo para pedir una devolución?*\n- *¿Qué casos son elegibles para reembolso?*\n- *¿Cuáles son los canales de atención?*",
        "sources": [],
    })

# ── Mostrar historial ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🛍️" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Fragmentos del documento usados"):
                for i, src in enumerate(msg["sources"], 1):
                    score_pct = int(src["score"] * 100)
                    st.markdown(
                        f'<span class="badge">Fragmento #{i} — relevancia {score_pct}%</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f'<div class="source-box">{src["chunk"][:300]}…</div>', unsafe_allow_html=True)

# ── Input del usuario ────────────────────────────────────────────────────────
if question := st.chat_input("Escribe tu pregunta aquí..."):
    # Mostrar pregunta del usuario
    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # Obtener respuesta del agente
    with st.chat_message("assistant", avatar="🛍️"):
        with st.spinner("🔍 Buscando en el documento..."):
            result = engine.ask(question)
        answer = result["answer"]
        sources = result["sources"]

        st.markdown(answer)
        if sources:
            with st.expander("📎 Fragmentos del documento usados"):
                for i, src in enumerate(sources, 1):
                    score_pct = int(src["score"] * 100)
                    st.markdown(
                        f'<span class="badge">Fragmento #{i} — relevancia {score_pct}%</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f'<div class="source-box">{src["chunk"][:300]}…</div>', unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

# ── Sidebar con info ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ℹ️ Sobre este agente")
    st.markdown("""
Este agente usa **RAG** (Retrieval-Augmented Generation):

1. 📄 **Lee** el PDF de políticas
2. ✂️ **Divide** el texto en fragmentos
3. 🔢 **Vectoriza** cada fragmento
4. 🔍 **Busca** los más relevantes a tu pregunta
5. 🤖 **Cohere** genera la respuesta final
""")
    st.divider()
    st.markdown("**Documento fuente:**")
    st.code("caso1.pdf — Política de Reembolsos\ny Devoluciones de BimBam Buy")

    st.divider()
    if st.button("🗑️ Limpiar conversación"):
        st.session_state.messages = []
        st.rerun()
