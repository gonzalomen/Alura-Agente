"""
rag_engine.py — Motor RAG para BimBam Buy
Stack: pypdf + Cohere Embeddings + FAISS + Cohere Chat
Sin modelos locales — todo via API de Cohere (tier gratuito)
Compatible con Python 3.8+
"""

import os
import pickle
from pathlib import Path
from dotenv import load_dotenv

import cohere
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
import numpy as np

# -- Configuracion -----------------------------------------------------------
ROOT_DIR = Path(__file__).parent.parent  # raiz del proyecto (d:\challenge\)
load_dotenv(ROOT_DIR / ".env")
COHERE_API_KEY   = os.getenv("COHERE_API_KEY", "")
EMBED_MODEL      = "embed-multilingual-v3.0"   # soporta español, gratis
CHAT_MODEL       = "command-r-plus-08-2024"     # modelo chat actualizado de Cohere

# -- Rutas -------------------------------------------------------------------
PDF_PATH    = ROOT_DIR / "data" / "caso1.pdf"
INDEX_DIR   = ROOT_DIR / "storage" / "faiss_index"
INDEX_FILE  = INDEX_DIR / "index.faiss"
CHUNKS_FILE = INDEX_DIR / "chunks.pkl"


# -- 1. Lectura del PDF ------------------------------------------------------

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Lee todas las paginas del PDF y retorna el texto completo."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    full_text = "\n\n".join(pages)
    print(f"[OK] PDF leido: {len(reader.pages)} paginas, {len(full_text)} caracteres")
    return full_text


# -- 2. Chunking -------------------------------------------------------------

def split_text(text: str) -> list:
    """Divide el texto en chunks con overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_text(text)
    print(f"[OK] Texto dividido en {len(chunks)} chunks")
    return chunks


# -- 3. Embeddings via Cohere API -------------------------------------------

def embed_texts(client: cohere.ClientV2, texts: list, input_type: str) -> np.ndarray:
    """Vectoriza textos usando la API de Cohere."""
    response = client.embed(
        texts=texts,
        model=EMBED_MODEL,
        input_type=input_type,   # 'search_document' o 'search_query'
        embedding_types=["float"],
    )
    vectors = np.array(response.embeddings.float_, dtype="float32")
    return vectors


# -- 4. Construccion del indice FAISS ----------------------------------------

def build_and_save_index(client: cohere.ClientV2, chunks: list):
    """Crea embeddings, construye el indice FAISS y lo guarda en disco."""
    print("[INFO] Creando embeddings con Cohere (esto puede tardar un momento)...")

    # Cohere limita a 96 textos por llamada en el tier gratuito
    BATCH_SIZE = 90
    all_vectors = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        vecs = embed_texts(client, batch, input_type="search_document")
        all_vectors.append(vecs)
        print(f"  Batch {i // BATCH_SIZE + 1}/{(len(chunks) - 1) // BATCH_SIZE + 1} listo")

    embeddings = np.vstack(all_vectors)

    # Normalizar para busqueda coseno
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)
    print(f"[OK] Indice FAISS guardado ({index.ntotal} vectores de dim {dim})")
    return index


def load_index():
    """Carga el indice FAISS y chunks desde disco."""
    index = faiss.read_index(str(INDEX_FILE))
    with open(CHUNKS_FILE, "rb") as f:
        chunks = pickle.load(f)
    print(f"[OK] Indice cargado desde disco ({index.ntotal} vectores)")
    return index, chunks


# -- 5. Recuperacion de chunks relevantes ------------------------------------

def retrieve_chunks(
    client: cohere.ClientV2,
    query: str,
    index,
    chunks: list,
    top_k: int = 4,
) -> list:
    """Busca los chunks mas relevantes para la pregunta."""
    query_vec = embed_texts(client, [query], input_type="search_query")
    faiss.normalize_L2(query_vec)
    distances, indices = index.search(query_vec, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            results.append({
                "chunk": chunks[idx],
                "score": float(distances[0][i]),
                "index": int(idx),
            })
    return results


# -- 6. Generacion de respuesta con Cohere Chat ------------------------------

def build_prompt(question: str, context_chunks: list) -> str:
    """Construye el prompt RAG."""
    context = "\n\n---\n\n".join([c["chunk"] for c in context_chunks])
    return f"""Eres un asistente experto en politicas internas de BimBam Buy.
Responde la pregunta basandote UNICAMENTE en el siguiente contexto extraido del documento oficial.
Si la informacion no esta en el contexto, dilo claramente.
Responde siempre en espanol, de forma clara y concisa.

CONTEXTO DEL DOCUMENTO:
{context}

PREGUNTA:
{question}

RESPUESTA:"""


def call_cohere_chat(client: cohere.ClientV2, prompt: str) -> str:
    """Llama a Cohere Chat para generar la respuesta."""
    try:
        response = client.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.message.content[0].text
    except Exception as e:
        return f"[ERROR] Cohere Chat: {str(e)}"


# -- Clase principal ---------------------------------------------------------

class RAGEngine:
    """Motor RAG completo: indexa el PDF y responde preguntas con Cohere."""

    def __init__(self):
        print("[INIT] Iniciando motor RAG de BimBam Buy...")

        if not COHERE_API_KEY:
            raise ValueError("[ERROR] COHERE_API_KEY no encontrada en .env")

        self.client = cohere.ClientV2(COHERE_API_KEY)

        if INDEX_FILE.exists() and CHUNKS_FILE.exists():
            print("[INFO] Cargando indice existente desde disco...")
            self.index, self.chunks = load_index()
        else:
            print("[INFO] Procesando PDF por primera vez...")
            raw_text = extract_text_from_pdf(PDF_PATH)
            self.chunks = split_text(raw_text)
            self.index = build_and_save_index(self.client, self.chunks)

        print(f"[READY] Motor listo. {len(self.chunks)} chunks indexados.")

    def ask(self, question: str) -> dict:
        """Responde una pregunta sobre el documento."""
        relevant = retrieve_chunks(self.client, question, self.index, self.chunks)
        prompt   = build_prompt(question, relevant)
        answer   = call_cohere_chat(self.client, prompt)
        return {"answer": answer, "sources": relevant}


# -- Test desde terminal -----------------------------------------------------

if __name__ == "__main__":
    engine = RAGEngine()
    print("\n" + "=" * 60)
    print("TEST DEL AGENTE RAG - BimBam Buy")
    print("=" * 60)

    preguntas = [
        "Cuantos dias tengo para solicitar una devolucion?",
        "Cuales son los canales de atencion disponibles?",
        "Que pasa si el producto llego danado?",
    ]

    for pregunta in preguntas:
        print(f"\nPREGUNTA: {pregunta}")
        resultado = engine.ask(pregunta)
        print(f"RESPUESTA: {resultado['answer']}")
        print("-" * 40)
