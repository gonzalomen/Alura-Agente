# 🛍️ Agente RAG — BimBam Buy

> Asistente de lenguaje natural para consultar la **Política de Reembolsos y Devoluciones** de BimBam Buy.  
> Construido con **RAG** (Retrieval-Augmented Generation) usando Cohere + FAISS + Streamlit e implementado en **Oracle Cloud Infrastructure (OCI)**.

---

## 📋 Tabla de Contenidos

- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Cumplimiento de las 3 Etapas](#-cumplimiento-de-las-3-etapas-del-desafío)
- [Deploy en OCI](-deploy-en-oci)
- [Arquitectura](-arquitectura)
- [Stack Tecnológico](#-stack-tecnológico)
- [Ejemplos de Preguntas y Respuestas](#-ejemplos-de-preguntas-y-respuestas)
- [Instrucciones para Ejecutar](#-instrucciones-para-ejecutar)
- [Estructura del Proyecto](#estructura-del-proyecto)

---


## 📌 Descripción del Proyecto

Este proyecto implementa un **agente conversacional basado en RAG (Retrieval-Augmented Generation)** que permite a cualquier usuario consultar en lenguaje natural el documento oficial de Políticas de Reembolsos y Devoluciones de BimBam Buy.

En lugar de buscar manualmente en el PDF, el usuario simplemente escribe su pregunta y el agente:
1. Recupera los fragmentos más relevantes del documento.
2. Genera una respuesta precisa y contextualizada usando un LLM.
3. Muestra las fuentes exactas del documento utilizadas para construir la respuesta.

---

## 🎯 Cumplimiento de las 3 Etapas del Desafío

Este proyecto resuelve de forma completa las **tres etapas** exigidas por el Challenge Alura Agente:

| Etapa | Requisito del desafío | Cómo se cumple en este proyecto |
|-------|-----------------------|---------------------------------|
| **1** | Elegir un documento (PDF/CSV) y crear código que **lea y procese** ese archivo | Se lee el PDF `caso1.pdf` con `pypdf`, se divide en chunks con `RecursiveCharacterTextSplitter` y se generan embeddings con Cohere (`embed-multilingual-v3.0`). El contenido queda indexado en FAISS. |
| **2** | Construir un **agente de IA** que responda preguntas sobre el documento | El usuario hace una pregunta en lenguaje natural → se recuperan los 4 fragmentos más relevantes → Cohere (`command-r-plus-08-2024`) genera una respuesta clara y contextualizada, mostrando las fuentes utilizadas. |
| **3** | Hacer el **deploy en la nube de Oracle (OCI)** | La aplicación está desplegada públicamente en una instancia Always Free de Oracle Linux. |

---

## ☁️ Deploy en OCI

La aplicación está desplegada y disponible públicamente en Oracle Cloud Infrastructure (OCI) usando una instancia **Always Free** de Oracle Linux.

**URL pública del agente:**  
🌐 [http://136.248.76.171:8501](http://136.248.76.171:8501)

---

![Agente Desplegado](image.png)

---

## 🏗️ Arquitectura

El sistema sigue el patrón clásico de RAG en dos fases: **indexación** y **consulta**.

```
┌─────────────────────────────────────────────────────────────────┐
│                        FASE 1: INDEXACIÓN                       │
│                     (solo en la primera ejecución)              │
│                                                                 │
│   caso1.pdf                                                     │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────┐    ┌──────────────────┐    ┌───────────────────┐  │
│  │ pypdf   │───▶│ RecursiveText    │───▶│ Cohere Embed API  │  │
│  │ (lector)│    │ Splitter         │    │ embed-multilingual │  │
│  └─────────┘    │ chunk=600 chars  │    │ -v3.0             │  │
│                 │ overlap=80 chars │    └────────┬──────────┘  │
│                 └──────────────────┘             │ vectores    │
│                                                  ▼             │
│                                         ┌─────────────────┐   │
│                                         │  FAISS Index    │   │
│                                         │  (guardado en   │   │
│                                         │   disco)        │   │
│                                         └─────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       FASE 2: CONSULTA                          │
│                    (en cada pregunta del usuario)               │
│                                                                 │
│  Pregunta del usuario                                           │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────────────┐    ┌───────────────────┐                 │
│  │ Cohere Embed API │───▶│  FAISS            │                 │
│  │ (query vector)   │    │  Búsqueda top-4   │                 │
│  └──────────────────┘    │  por similitud    │                 │
│                          │  coseno           │                 │
│                          └────────┬──────────┘                 │
│                                   │ chunks relevantes           │
│                                   ▼                             │
│                          ┌─────────────────────┐               │
│                          │  Prompt RAG         │               │
│                          │  (pregunta +        │               │
│                          │   contexto)         │               │
│                          └────────┬────────────┘               │
│                                   │                             │
│                                   ▼                             │
│                          ┌─────────────────────┐               │
│                          │ Cohere Chat API     │               │
│                          │ command-r-plus      │               │
│                          │ -08-2024            │               │
│                          └────────┬────────────┘               │
│                                   │                             │
│                                   ▼                             │
│                    Respuesta + Fuentes en Streamlit             │
└─────────────────────────────────────────────────────────────────┘
```

### Flujo Detallado

| Paso | Componente | Descripción |
|------|-----------|-------------|
| 1 | **`pypdf`** | Lee todas las páginas del PDF y extrae el texto completo |
| 2 | **`RecursiveCharacterTextSplitter`** | Divide el texto en fragmentos de 600 caracteres con 80 de solapamiento para no perder contexto en los cortes |
| 3 | **`Cohere Embeddings`** | Convierte cada fragmento en un vector numérico usando `embed-multilingual-v3.0` (compatible con español) |
| 4 | **`FAISS`** | Almacena los vectores en un índice de similitud coseno y lo persiste en disco (`faiss_index/`) |
| 5 | **Consulta** | Al recibir una pregunta, se vectoriza y se buscan los 4 fragmentos más similares |
| 6 | **`Cohere Chat`** | Se construye un prompt RAG con los fragmentos recuperados y se genera la respuesta con `command-r-plus-08-2024` |
| 7 | **`Streamlit`** | Muestra la respuesta en una interfaz conversacional con las fuentes expandibles |

---

## 🔧 Stack Tecnológico

| Categoría | Tecnología | Versión |
|-----------|-----------|---------|
| Interfaz web | [Streamlit](https://streamlit.io/) | ≥ 1.35.0 |
| LLM + Embeddings | [Cohere API](https://cohere.com/) | `command-r-plus-08-2024` / `embed-multilingual-v3.0` |
| Orquestación texto | [LangChain](https://python.langchain.com/) | ≥ 0.2.0 |
| Vector store | [FAISS](https://faiss.ai/) (CPU) | ≥ 1.7.0 |
| Lectura de PDF | [pypdf](https://pypdf.readthedocs.io/) | ≥ 5.0.0 |
| Variables de entorno | [python-dotenv](https://pypi.org/project/python-dotenv/) | ≥ 1.0.0 |
| Runtime | Python | 3.8+ |

---

## 💬 Ejemplos de Preguntas y Respuestas

---

### Pregunta 1 — Plazos de devolución

**Usuario:** ¿Cuántos días tengo para pedir una devolución?

**Agente:**
> Según el contexto, el plazo para solicitar una devolución depende del motivo de la misma:
> - Si se trata de un retracto de compra, es decir, si el cliente cambia de opinión, tiene 10 días corridos desde la recepción del pedido.
> - En caso de producto incorrecto, faltante o con daño visible, la solicitud debe realizarse dentro de las 48 horas posteriores a la entrega.
> - Para fallas de funcionamiento, el plazo es el período de garantía aplicable al producto, pero no se especifica el número de días.
> - Es importante destacar que estos plazos son específicos para cada caso y deben cumplirse para que la devolución sea aceptada.

---

### Pregunta 2 — Casos elegibles para reembolso

**Usuario:** ¿Qué casos son elegibles para reembolso?

**Agente:**
> Los casos elegibles para reembolso son:
> - Retracto: cuando el cliente decide no quedarse con el producto por motivos personales, siempre que no sea una categoría excluida.
> - Error de despacho: si el producto recibido no es el que se pidió.
> - Producto dañado: cuando el artículo presenta un daño visible al momento de la entrega y se reporta en un plazo de 48 horas.
> - Falla cubierta por garantía: si el producto falla debido a problemas de fabricación o materiales durante el período de garantía.

---

### Pregunta 3 — Canales oficiales de devolución

**Usuario:** ¿Cuáles son los canales oficiales para solicitar una devolución?

**Agente:**
> Los canales oficiales para solicitar una devolución son:
> - Centro de ayuda en la web
> - Formulario de postventa
> - Chat de soporte
> - Correo de atención al cliente 

---

## 🚀 Instrucciones para Ejecutar

### Prerrequisitos

- Python **3.8 o superior** instalado
- Una cuenta gratuita en [Cohere](https://dashboard.cohere.com/) para obtener tu API Key
- El archivo `caso1.pdf` en la raíz del proyecto

### 1. Clonar el repositorio

```bash
git https://github.com/ducmar-JesDve/challange-alura-agente.git
cd challange-alura-agente
```

### 2. Crear y activar un entorno virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto con tu API Key de Cohere:

```env
COHERE_API_KEY=tu_api_key_aqui
```

> 💡 Puedes obtener tu API Key gratuita en [dashboard.cohere.com](https://dashboard.cohere.com/api-keys)

### 5. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`.

> **Primera ejecución:** El agente leerá el PDF, generará los embeddings y construirá el índice FAISS. Este proceso puede tomar entre 30 y 60 segundos. Las siguientes ejecuciones serán instantáneas gracias al índice guardado en disco.

### 6. (Opcional) Probar desde terminal sin interfaz gráfica

```bash
python -m core.rag_engine
```

Ejecuta 3 preguntas de prueba automáticamente y muestra las respuestas en consola.

---

### Estructura del Proyecto

```
\challenge\
├── .env
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── core\
│   ├── __init__.py
│   └── rag_engine.py
├── data\
│   └── caso1.pdf
└── storage\
    └── faiss_index\
        ├── chunks.pkl
        └── index.faiss
```

### Solución de Problemas Comunes

| Problema | Solución |
|----------|---------|
| `COHERE_API_KEY no encontrada` | Verifica que el archivo `.env` existe en la raíz y contiene la clave correcta |
| `ModuleNotFoundError: faiss` | Ejecuta `pip install faiss-cpu` |
| `ModuleNotFoundError: core` | Ejecuta siempre desde la raíz del proyecto (`d:\challenge`) |
| La app no abre el navegador | Abre manualmente `http://localhost:8501` |
| Error en embeddings (rate limit) | La versión gratuita de Cohere tiene límite de velocidad; espera unos segundos y reintenta |
| `FileNotFoundError: caso1.pdf` | Asegúrate de que el archivo PDF está en la carpeta `data/` |

---


## 📄 Licencia

Proyecto desarrollado como parte del Challenge Alura Agente – ONE IA FOR TECH.
Todos los derechos sobre el documento `caso1.pdf` pertenecen a BimBam Buy.

---

<p align="center">
  Hecho con ❤️ usando Cohere · FAISS · Streamlit · Oracle Cloud
</p>
