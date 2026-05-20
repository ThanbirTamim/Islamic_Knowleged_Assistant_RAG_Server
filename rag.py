import os
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# =========================================================
# CONFIG
# =========================================================

INDEX_FILE = "faiss_index.bin"
DOC_FILE = "documents.npy"

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 64

# =========================================================
# LOAD MODEL
# =========================================================

print("🔄 Loading embedding model...")

embed_model = SentenceTransformer(EMBED_MODEL)

# =========================================================
# BUILD DATASET
# =========================================================

def admin_mode():

    hadith_csv = "all_hadiths_clean.csv"
    quran_csv = "The Quran Dataset.csv"

    if not os.path.exists(hadith_csv):
        print("❌ Hadith dataset missing")
        return

    if not os.path.exists(quran_csv):
        print("❌ Quran dataset missing")
        return

    print("📂 Loading datasets...")

    hadith_df = pd.read_csv(hadith_csv)
    quran_df = pd.read_csv(quran_csv)

    texts = []

    # =====================================================
    # HADITH
    # =====================================================

    print("📖 Processing Hadith...")

    for _, r in hadith_df.iterrows():

        text = f"""
Source: {r.get('source', '')}

Chapter: {r.get('chapter', '')}

Hadith No: {r.get('hadith_no', '')}

Arabic:
{r.get('text_ar', '')}

English:
{r.get('text_en', '')}
"""

        texts.append(text.strip())

    # =====================================================
    # QURAN
    # =====================================================

    print("📖 Processing Quran...")

    for _, r in quran_df.iterrows():

        text = f"""
Source: Quran

Surah Name English:
{r.get('surah_name_en', '')}

Surah Name Arabic:
{r.get('surah_name_ar', '')}

Surah Name Roman:
{r.get('surah_name_roman', '')}

Surah No:
{r.get('surah_no', '')}

Ayah No (Surah):
{r.get('ayah_no_surah', '')}

Ayah No (Quran):
{r.get('ayah_no_quran', '')}

Juz No:
{r.get('juz_no', '')}

Place of Revelation:
{r.get('place_of_revelation', '')}

Arabic:
{r.get('ayah_ar', '')}

English:
{r.get('ayah_en', '')}
"""

        texts.append(text.strip())

    print(f"📊 Total documents: {len(texts)}")

    # =====================================================
    # EMBEDDINGS
    # =====================================================

    print("🔄 Generating embeddings...")

    embeddings = embed_model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    # =====================================================
    # FAISS INDEX
    # =====================================================

    print("🔄 Building FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # =====================================================
    # SAVE
    # =====================================================

    print("💾 Saving files...")

    faiss.write_index(index, INDEX_FILE)

    np.save(
        DOC_FILE,
        np.array(texts, dtype=object)
    )

    print("✅ FAISS index built successfully")

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    admin_mode()


# import os
# import faiss
# import numpy as np
# import pandas as pd
# from sentence_transformers import SentenceTransformer
#
# # =========================
# # CONFIG
# # =========================
#
# INDEX_FILE = "faiss_index.bin"
# DOC_FILE = "documents.npy"
#
# EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
# BATCH_SIZE = 64
#
# # =========================
# # LOAD MODEL
# # =========================
#
# print("🔄 Loading embedding model...")
# embed_model = SentenceTransformer(EMBED_MODEL)
#
# # =========================
# # BUILD DATASET
# # =========================
#
# def admin_mode():
#
#     hadith_csv = "all_hadiths_clean.csv"
#     quran_csv = "The Quran Dataset.csv"
#
#     if not os.path.exists(hadith_csv) or not os.path.exists(quran_csv):
#         print("❌ Dataset missing")
#         return
#
#     hadith_df = pd.read_csv(hadith_csv)
#     quran_df = pd.read_csv(quran_csv)
#
#     texts = []
#
#     # -------------------------
#     # HADITH
#     # -------------------------
#     for _, r in hadith_df.iterrows():
#         texts.append(f"""
# Source: {r.get('source','')}
# Hadith No: {r.get('hadith_no','')}
# Arabic: {r.get('text_ar','')}
# English: {r.get('text_en','')}
# """.strip())
#
#     # -------------------------
#     # QURAN
#     # -------------------------
#     for _, r in quran_df.iterrows():
#         texts.append(f"""
# Source: Quran
# Surah: {r.get('surah_name_en','')} ({r.get('surah_no','')})
# Ayah: {r.get('ayah_no_surah','')}
# Arabic: {r.get('ayah_ar','')}
# English: {r.get('ayah_en','')}
# """.strip())
#
#     print(f"📊 Total docs: {len(texts)}")
#
#     # =========================
#     # EMBEDDINGS
#     # =========================
#
#     embeddings = embed_model.encode(
#         texts,
#         batch_size=BATCH_SIZE,
#         convert_to_numpy=True,
#         normalize_embeddings=True
#     )
#
#     embeddings = np.array(embeddings, dtype=np.float32)
#
#     # =========================
#     # FAISS INDEX (IMPORTANT FIX)
#     # =========================
#
#     dim = embeddings.shape[1]
#
#     index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized vectors
#     index.add(embeddings)
#
#     # =========================
#     # SAVE
#     # =========================
#
#     faiss.write_index(index, INDEX_FILE)
#     np.save(DOC_FILE, np.array(texts, dtype=object))
#
#     print("✅ FAISS index built successfully")
#
# # =========================
# # RUN
# # =========================
#
# if __name__ == "__main__":
#     admin_mode()