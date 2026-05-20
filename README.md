# 🧠 Offline Islamic RAG Knowledge Assistant

### Dev: Thanbir

---

# 📌 Project Overview

This project is a fully offline **Retrieval-Augmented Generation (RAG)** system built using:

* Python
* FAISS (Vector Vector Database)
* SentenceTransformers (Multilingual Embeddings)
* Ollama (Local LLM – Mistral)
* Sahih Bukhari Dataset (CSV)
* Qur'an Dataset (6236+ Ayah CSV)

The system allows:

* Loading 35,000+ Hadith
* Loading 6,236+ Qur'an verses
* Multilingual search (Arabic + English)
* Offline LLM responses
* Secure internal knowledge assistant

Everything runs locally. No internet required after setup.

---

# 🏗 System Architecture

User Query
→ Convert to embedding (multilingual model)
→ FAISS retrieves most relevant documents
→ Retrieved context sent to Mistral (Ollama)
→ Final answer generated strictly from context

This is called **Retrieval-Augmented Generation (RAG)**.

---

# 📂 Project Structure

```
RAG_Server/
│
├── rag.py
├── all_hadiths_clean.csv
├── The Quran Dataset.csv
├── faiss_index.bin
├── documents.npy
├── venv/
└── README.md
```

---

# ⚙️ Requirements

* macOS (Apple Silicon recommended)
* Python 3.9+
* Homebrew
* Ollama installed
* Mistral model downloaded
* 8GB+ RAM recommended
* ~3GB disk space

---

# 🚀 COMPLETE SETUP GUIDE

---

## 1️⃣ Install Homebrew (if not installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Add to PATH:

```bash
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"
```

---

## 2️⃣ Install Python

```bash
brew install python
```

Check:

```bash
python3 --version
```

---

## 3️⃣ Create Project Folder

```bash
mkdir RAG_Server
cd RAG_Server
```

---

## 4️⃣ Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 5️⃣ Install Required Python Packages

```bash
pip install faiss-cpu sentence-transformers pandas numpy ollama
```

---

## 6️⃣ Install Ollama

Download from:

https://ollama.com

After installation:

```bash
ollama pull mistral
```

Test model:

```bash
ollama run mistral
```

Type a test prompt.
Exit with:

```
/exit
```

---

# 📥 Dataset Requirements

Place these files inside project directory:

```
all_hadiths_clean.csv
The Quran Dataset.csv
```

---

# 🧠 Embedding Model Used

```
paraphrase-multilingual-MiniLM-L12-v2
```

Supports:

* Arabic queries
* English queries
* Cross-language semantic search

---

# ▶️ Running The System

---

## 🔹 Step 1: Activate Environment

```bash
source venv/bin/activate
```

---

## 🔹 Step 2: Start Ollama Server

In Terminal 1:

```bash
ollama serve
```

Keep running.

---

## 🔹 Step 3: Build Knowledge Base (Admin Mode)

In Terminal 2:

```bash
python rag.py admin
```

This will:

* Load Hadith dataset
* Load Qur'an dataset
* Combine Arabic + English text
* Generate embeddings
* Store in FAISS
* Save documents in `documents.npy`

⚠ First run may take 8–15 minutes (41k+ entries).

---

## 🔹 Step 4: Query Mode (Client Mode)

```bash
python rag.py query
```

Example queries:

```
What does the Quran say about patience?
Hadith about intention
ما قال النبي عن النية؟
Which Surah talks about mercy?
```

Type:

```
exit
```

to stop.

---

# 📦 Stored Files Explained

| File                  | Purpose                        |
| --------------------- | ------------------------------ |
| faiss_index.bin       | Stores vector embeddings       |
| documents.npy         | Stores original formatted text |
| all_hadiths_clean.csv | Hadith source data             |
| The Quran Dataset.csv | Qur'an source data             |

---

# 🔄 How To Reset Knowledge Base

If:

* Dataset updated
* Embedding model changed
* Ingestion failed
* You want clean rebuild

Delete:

```bash
rm faiss_index.bin documents.npy
```

Then rebuild:

```bash
python rag.py admin
```

---

# 📊 Dataset Size

| Dataset       | Rows     |
| ------------- | -------- |
| Sahih Bukhari | ~35,000  |
| Qur'an        | 6,236    |
| Total         | ~41,000+ |

---

# ⚡ Performance Notes (Mac M2)

* Embedding build: 8–15 minutes
* FAISS search: < 1 second
* Fully offline after setup

---

# 🔒 Security & Privacy

* No cloud APIs
* No OpenAI calls
* No external servers
* Runs entirely locally
* Suitable for internal knowledge system

---

# 🎯 Features

✅ Multilingual semantic search
✅ Quran + Hadith unified knowledge base
✅ Context-restricted LLM answers
✅ Offline AI assistant
✅ Scalable architecture

---

# 🚀 Future Improvements (Optional)

* Search by Surah number
* Search by Hadith number
* Metadata filtering
* Hybrid keyword + vector search
* Reranking model
* FastAPI REST API
* Web UI
* Tafsir dataset integration
* Separate index per dataset

---

# 🏁 Usage Commands Summary

```
python rag.py admin
python rag.py query
```

---

# 🧠 Final System Capabilities

You now have:

📖 Qur'an + Sahih Bukhari
🌍 Arabic + English support
💻 Fully Offline LLM
🧠 Production-scale RAG
🔐 Private Islamic Knowledge Assistant


source venv/bin/activate
uvicorn image_api:app --host 0.0.0.0 --port 8001

ngrok http 8000
---