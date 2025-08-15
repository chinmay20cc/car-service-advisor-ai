# 🚗 Car Service Advisor — AI + Vector DB (FAISS)

A minimal, local-first prototype you can run on your laptop. It retrieves answers from your own knowledge base (TXT files) using **SentenceTransformers** embeddings + **FAISS** vector search, and optionally uses **OpenAI** to generate polished, helpful replies.

## ✨ Features
- Streamlit chat interface
- Local vector search (FAISS) over your TXT files
- Transparent retrieved sources
- Optional OpenAI LLM (gpt-4o or gpt-4o-mini) for final answer
- Drop-in data files: put more TXT into `backend/data/`

---

## 🚀 Quick Start

```bash
# 1) Create a virtualenv (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Add your OpenAI key (optional but recommended)
cp .env.example .env
# then edit .env and set OPENAI_API_KEY

# 4) Run the app
streamlit run app.py
```

Open the link Streamlit prints in your terminal.

---

## 🧠 How it works

1. TXT files in `backend/data/` are chunked and embedded with `all-MiniLM-L6-v2` (384-dim).
2. FAISS performs nearest-neighbor search to find the most relevant chunks.
3. The retrieved chunks are shown for transparency.
4. If an OpenAI key is provided, the app asks the LLM to answer with those chunks as context.

---

## 📁 Project Structure

```
.
├── app.py                  # Streamlit UI + retrieval-augmented generation
├── vector_store.py         # FAISS + SentenceTransformers logic
├── backend/
│   └── data/               # Your knowledge base (.txt)
├── requirements.txt
├── README.md
└── .env.example
```

---

## 🧩 Adding Knowledge

- Simply drop more `.txt` files into `backend/data/`
- Examples: service schedules, maintenance tips, internal SOPs
- Restart the app after adding files

---

## 🔐 Environment Variables (.env)

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini   # or gpt-4o
```

If no API key is present or you uncheck "Use OpenAI", the app will respond with a context-based summary (no LLM).

---

## 🛠️ Tech Choices

- **Embeddings**: SentenceTransformers `all-MiniLM-L6-v2` (fast, small)
- **Vector DB**: FAISS (CPU)
- **UI**: Streamlit
- **LLM (optional)**: OpenAI Chat Completions API

---

## 🧪 Tips

- Keep chunks concise and specific for better retrieval.
- Include model/year-specific notes if your advisor targets particular vehicles.
- Consider adding YAML front matter in TXT for richer metadata later.

---

## ⚠️ Disclaimer

This tool provides informational assistance only. Always verify with a qualified technician before performing maintenance or repairs.
