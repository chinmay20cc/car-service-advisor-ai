
import os
import streamlit as st
from dotenv import load_dotenv
from vector_store import VectorStore
import requests
import time

# Optional: Use OpenAI for answer generation
# We'll call the REST API directly so users don't need openai python SDK.
# This keeps requirements light.
# If no OPENAI_API_KEY is provided, we fall back to a "context-only" response.

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

st.set_page_config(page_title="Car Service Advisor", page_icon="🚗", layout="centered")

@st.cache_resource(show_spinner=True)
def load_vector_store():
    return VectorStore(data_path="backend/data")

vs = load_vector_store()

st.title("🚗 Car Service Advisor (AI + Vector DB)")
st.caption("Type your car service question. The app retrieves relevant knowledge (FAISS + SentenceTransformers) and uses an LLM to answer.")

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: {role: "user"/"assistant", "content": str}

def call_openai(messages, temperature=0.2, max_tokens=400):
    if not OPENAI_API_KEY:
        return None
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        else:
            return f"(OpenAI API error {resp.status_code}) {resp.text}"
    except Exception as e:
        return f"(OpenAI call failed) {e}"

with st.expander("🔧 Retrieved Knowledge Base Chunks (for transparency)"):
    st.write("The app shows the top matches from the vector search for each question.")

query = st.text_input("Ask about maintenance, noises, schedules, etc.", placeholder="e.g., My brakes are squeaking; what should I do?")
col1, col2 = st.columns([1,1])
with col1:
    top_k = st.slider("Top-K retrieval", 1, 8, 4)
with col2:
    use_llm = st.checkbox("Use OpenAI for answer", value=True, help="If OFF or no API key, you'll get a context-based summary.")

if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        # 1) Retrieve
        with st.spinner("Searching knowledge base..."):
            results = vs.search(query, top_k=top_k)

        # Show retrieval
        with st.expander("Retrieved Chunks", expanded=False):
            for r in results:
                st.markdown(f"**{r['rank']}. Source:** {r['metadata'].get('source','N/A')}  \n"
                            f"**Distance:** {r['distance']:.4f}  \n"
                            f"{r['text']}")

        # 2) Build context
        context_blocks = [f"[{i+1}] ({r['metadata'].get('source','N/A')}): {r['text']}" for i, r in enumerate(results)]
        context_text = "\n\n".join(context_blocks)

        # 3) Compose messages
        system_msg = "You are a professional car service advisor. Be concise, practical, and safety-first. If unsure, say what to inspect and why."
        user_msg = f"""
Question: {query}

Use ONLY the information from these retrieved notes when possible. If something is missing, say what additional inspection is needed.

Retrieved Notes:
{context_text}
"""
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]

        # 4) Generate
        if use_llm and OPENAI_API_KEY:
            with st.spinner("Thinking..."):
                answer = call_openai(messages)
        else:
            # Simple deterministic fallback using context only
            answer = (
                "Here’s what I found from the knowledge base (no LLM used):\n\n" +
                "\n\n".join([f"- {r['text']}" for r in results]) +
                "\n\nIf your question needs more detail, enable OpenAI in the checkbox above and set your API key in .env."
            )

        # 5) Display
        st.session_state.history.append({"role": "user", "content": query})
        st.session_state.history.append({"role": "assistant", "content": answer})

# Chat history rendering
for msg in st.session_state.history:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Advisor:** {msg['content']}")

st.markdown("---")
st.markdown("**Setup:** Put your text files in `backend/data/` and restart the app.  \n"
            "Optional: create `.env` with `OPENAI_API_KEY=...` and (optionally) `OPENAI_MODEL=gpt-4o` or `gpt-4o-mini`.")
