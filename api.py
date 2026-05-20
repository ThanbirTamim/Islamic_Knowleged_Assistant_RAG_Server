import os
import faiss
import numpy as np
import ollama
import asyncio

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer
from langdetect import detect

# =========================================================
# CONFIG
# =========================================================

INDEX_FILE = "faiss_index.bin"
DOC_FILE = "documents.npy"

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

LLM_MODEL = "qwen2.5:3b"

TOP_K = 5

MAX_CONCURRENCY = 5

# =========================================================
# APP
# =========================================================

app = FastAPI(title="Islamic RAG API")

semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

# =========================================================
# LOAD MODELS
# =========================================================

print("🔄 Loading embedding model...")

embed_model = SentenceTransformer(EMBED_MODEL)

print("🔄 Loading FAISS index...")

index = faiss.read_index(INDEX_FILE)

print("🔄 Loading documents...")

documents = list(
    np.load(DOC_FILE, allow_pickle=True)
)

print(f"✅ Loaded {len(documents)} docs")

# =========================================================
# REQUEST MODEL
# =========================================================

class QueryRequest(BaseModel):
    question: str

# =========================================================
# HELPERS
# =========================================================

def detect_lang(text):

    try:
        return detect(text)
    except:
        return "en"

# =========================================================
# PROMPT
# =========================================================

def build_prompt(context, question, lang):

    lang_map = {
        "bn": "Bengali",
        "ar": "Arabic"
    }

    explain_lang = lang_map.get(
        lang,
        "English"
    )

    return f"""
You are a professional Islamic knowledge assistant.

STRICT RULES:

1. Use ONLY provided context
2. NEVER hallucinate
3. NEVER invent references
4. Preserve Arabic text exactly
5. If Quran referenced:
   MUST include:
   - Surah Name English
   - Surah Name Roman
   - Surah Number
   - Ayah No (Surah)
   - Ayah No (Quran)
6. If Hadith referenced:
   MUST include:
   - Hadith Source
   - Chapter
   - Hadith Number
7. If reference unavailable:
   say "Reference not available in dataset"
8. Explanation MUST be in {explain_lang}

================================================

REQUIRED RESPONSE FORMAT

📖 Quran References

- Surah Name English: <Name>
- Surah Name Roman: <Roman Name>
- Surah No: <Number>
- Ayah No (Surah): <Number>
- Ayah No (Quran): <Number>

Arabic:
<Arabic Verse>

Explanation ({explain_lang}):
<Explanation>

------------------------------------------------

📚 Hadith References

- Source: <Hadith Source>
- Chapter: <Chapter Name>
- Hadith No: <Number>

Arabic:
<Arabic Hadith>

Explanation ({explain_lang}):
<Explanation>

------------------------------------------------

🧠 Final Verdict:
<Conclusion>

================================================

Context:
{context}

Question:
{question}
"""

# =========================================================
# RETRIEVAL
# =========================================================

def retrieve(question):

    embedding = embed_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embedding = np.array(
        embedding,
        dtype=np.float32
    )

    # Safety check
    if embedding.shape[1] != index.d:

        raise ValueError(
            f"Embedding dim mismatch. "
            f"Embedding={embedding.shape[1]} "
            f"Index={index.d}"
        )

    distances, indices = index.search(
        embedding,
        TOP_K
    )

    docs = [
        documents[i]
        for i in indices[0]
    ]

    return "\n\n".join(docs)

# =========================================================
# API ENDPOINT
# =========================================================

@app.post("/query")
async def query(req: QueryRequest):

    async with semaphore:

        question = req.question.strip()

        if not question:

            return {
                "answer": "Please ask valid question"
            }

        language = detect_lang(question)

        context = retrieve(question)

        prompt = build_prompt(
            context,
            question,
            language
        )

        response = await asyncio.to_thread(
            ollama.chat,
            model=LLM_MODEL,
            options={
                "temperature": 0.2,
                "num_ctx": 4096
            },
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return {
            "answer": response["message"]["content"]
        }

# =========================================================
# STATIC FRONTEND
# =========================================================

if os.path.exists("static"):

    app.mount(
        "/",
        StaticFiles(directory="static", html=True),
        name="static"
    )