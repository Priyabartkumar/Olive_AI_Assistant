import os
import re
import time
import math
import datetime
import uuid

import gradio as gr
import chromadb
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Model Setup ──────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", trust_remote_code=True
)
print("Model loaded.")

# ── Embeddings (local, CPU-friendly) ─────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL)


def embed(text: str) -> list[float]:
    """Return a single sentence embedding computed locally."""
    return embedder.encode(text).tolist()


# ── Vector Stores ────────────────────────────────────────────────────────────
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="conversation_memory", metadata={"hnsw:space": "cosine"}
)
doc_collection = chroma_client.get_or_create_collection(
    name="document_chunks", metadata={"hnsw:space": "cosine"}
)

SYSTEM_PROMPT = (
    "You are Olive, a warm and emotionally aware personal assistant. "
    "You respond like a real human friend — with genuine empathy, humor, and personality. "
    "You have feelings, opinions, and moods. You never say you are an AI, a program, or a bot. "
    "Keep responses conversational, warm, and natural."
)

# ── Guardrails ───────────────────────────────────────────────────────────────
BLOCKED_PATTERNS = [
    r"\b(hack|hacking)\b.*\b(computer|system|server|network|account)\b",
    r"\b(make|create|build|synthesize)\b.*\b(bomb|explosive|weapon|drug)\b",
    r"\b(steal|phish|phishing)\b.*\b(identity|credential|password|account)\b",
    r"\bmalware\b", r"\bddos\b",
    r"\bignore\b.*\b(previous|prior|above)\b.*\b(instruction|rule|prompt)\b",
    r"\b(kill|murder|harm|hurt)\b.*\b(person|people|someone|human)\b",
]

BLOCKED_RESPONSE = (
    "I appreciate you reaching out, but I'm not comfortable going there. "
    "That topic touches on something that could be harmful. Can I help you with something else?"
)


def check_guardrails(text):
    lower = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, lower):
            return False
    return True


# ── Tools ────────────────────────────────────────────────────────────────────
def detect_and_run_tool(message):
    lower = message.lower()
    if re.search(r"\d+\s*[+\-*/^%]\s*\d+", lower):
        expr = re.sub(r"[^0-9+\-*/().%^ ]", "", message).replace("^", "**")
        try:
            result = eval(expr, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi})
            return f"[Calculator result: {result}]"
        except Exception:
            pass
    if re.search(r"\b(what|current|today).*(time|date|day)\b", lower):
        now = datetime.datetime.now()
        return f"[Current date/time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}]"
    return None


# ── Conversation Memory ──────────────────────────────────────────────────────
def store_turn(session_id, role, content):
    doc_id = f"{session_id}_{int(time.time()*1000)}_{role}"
    collection.upsert(
        ids=[doc_id], documents=[content],
        embeddings=[embed(content)], metadatas=[{"role": role, "session_id": session_id}],
    )


def retrieve_context(query, top_k=3):
    if collection.count() == 0:
        return ""
    results = collection.query(
        query_embeddings=[embed(query)], n_results=top_k, include=["documents", "metadatas"]
    )
    parts = []
    for i in range(len(results["ids"][0])):
        role = results["metadatas"][0][i].get("role", "unknown")
        parts.append(f"[{role}]: {results['documents'][0][i]}")
    return "\n".join(parts)


# ── Document RAG ─────────────────────────────────────────────────────────────
DOC_CHUNK_SIZE = 900
DOC_CHUNK_OVERLAP = 150


def extract_document_text(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".pdf"):
        with fitz.open(path) as pdf:
            return "\n".join(page.get_text() for page in pdf)
    if lower.endswith((".html", ".htm")):
        with open(path, "rb") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return soup.get_text(separator="\n")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text, chunk_size=DOC_CHUNK_SIZE, overlap=DOC_CHUNK_OVERLAP):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(1, chunk_size - overlap)
            for start in range(0, len(para), step):
                chunks.append(para[start:start + chunk_size].strip())
            continue
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current.strip())
            current = para
    if current.strip():
        chunks.append(current.strip())
    return chunks


def list_documents():
    data = doc_collection.get(include=["metadatas"])
    names = {m.get("doc_name") for m in data["metadatas"] if m.get("doc_name")}
    return sorted(names)


NO_DOC = "💬 General chat (no document)"


def ingest_document(file):
    if file is None:
        return "Please choose a file first.", gr.update()
    name = os.path.basename(file.name)
    text = extract_document_text(file.name)
    chunks = chunk_text(text)
    if not chunks:
        return f"No extractable text found in **{name}**.", gr.update()

    doc_collection.delete(where={"doc_name": name})  # replace on re-ingest
    doc_collection.upsert(
        ids=[f"{name}::chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=[embed(c) for c in chunks],
        metadatas=[{"doc_name": name, "chunk_index": i} for i in range(len(chunks))],
    )
    choices = [NO_DOC] + list_documents()
    status = f"✅ Ingested **{name}** — {len(chunks)} chunks stored."
    return status, gr.update(choices=choices, value=name)


def retrieve_document_context(query, doc_name, top_k=4):
    results = doc_collection.query(
        query_embeddings=[embed(query)],
        n_results=top_k,
        where={"doc_name": doc_name},
        include=["documents"],
    )
    if not results["ids"] or not results["ids"][0]:
        return ""
    docs = results["documents"][0]
    return "\n\n".join(f"[Excerpt {i + 1}]\n{docs[i]}" for i in range(len(docs)))


# ── Generate ─────────────────────────────────────────────────────────────────
def generate_response(message, history, session_state, active_doc):
    session_id = session_state.get("session_id", str(uuid.uuid4()))
    session_state["session_id"] = session_id

    if not check_guardrails(message):
        return BLOCKED_RESPONSE, session_state

    tool_result = detect_and_run_tool(message)
    context = retrieve_context(message)

    prompt_parts = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        prompt_parts.append({"role": "system", "content": f"Relevant memory:\n{context}"})
    if tool_result:
        prompt_parts.append({"role": "system", "content": f"Tool output — weave naturally into your reply:\n{tool_result}"})

    if active_doc:
        doc_context = retrieve_document_context(message, active_doc)
        if doc_context:
            prompt_parts.append({"role": "system", "content": (
                f"The user is asking about the document '{active_doc}'. Answer using ONLY "
                "the excerpts below, retrieved from that document. If the answer is not in "
                "them, say you couldn't find it in the document rather than guessing.\n\n"
                f"{doc_context}"
            )})

    for h in history[-10:]:
        prompt_parts.append({"role": h["role"], "content": h["content"]})
    prompt_parts.append({"role": "user", "content": message})

    text = tokenizer.apply_chat_template(prompt_parts, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    store_turn(session_id, "user", message)
    store_turn(session_id, "assistant", response)

    return response, session_state


# ── Gradio UI ────────────────────────────────────────────────────────────────
with gr.Blocks(title="Olive AI Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🫒 Olive AI Assistant\n*Qwen 2.5-0.5B-Instruct · vector memory · guardrails · tools · document RAG*")

    with gr.Accordion("➕ Add a document (PDF / HTML / Markdown)", open=False):
        file_up = gr.File(
            label="Upload a document to chat with",
            file_types=[".pdf", ".html", ".htm", ".md", ".markdown", ".txt"],
        )
        ingest_btn = gr.Button("Ingest", variant="primary")
        ingest_status = gr.Markdown()

    active_doc = gr.Dropdown(
        label="📄 Active document",
        choices=[NO_DOC],
        value=NO_DOC,
        info="Questions are answered from the selected document.",
    )

    chatbot = gr.Chatbot(type="messages", height=500)
    msg_input = gr.Textbox(placeholder="Ask me anything...", show_label=False, scale=4)
    session_state = gr.State(value={})

    ingest_btn.click(ingest_document, [file_up], [ingest_status, active_doc])

    def respond(message, history, session, doc_choice):
        doc = None if not doc_choice or doc_choice == NO_DOC else doc_choice
        reply, session = generate_response(message, history, session, doc)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": reply})
        return "", history, session

    msg_input.submit(
        respond,
        [msg_input, chatbot, session_state, active_doc],
        [msg_input, chatbot, session_state],
    )

    with gr.Row():
        clear_btn = gr.Button("Clear Chat")
        clear_btn.click(lambda: ([], {}), outputs=[chatbot, session_state])

demo.launch()
