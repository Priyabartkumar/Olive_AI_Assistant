---
title: Olive AI - Qwen 2.5 Assistant
emoji: 🫒
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: "5.34.0"
app_file: app.py
pinned: false
license: mit
models:
  - Qwen/Qwen2.5-0.5B-Instruct
---

# Olive AI - OSS Personal Assistant

A personal assistant powered by **Qwen 2.5-0.5B-Instruct** with vector search memory (ChromaDB), guardrails, tool use, and **document RAG**.

## Document RAG

Use **➕ Add a document** to upload a PDF / HTML / Markdown file. It's chunked, embedded, and stored in a ChromaDB collection. Pick it in the **📄 Active document** dropdown and your questions are answered grounded in that document.

Embeddings are computed **locally** with `sentence-transformers/all-MiniLM-L6-v2`. The model is small and runs comfortably on a free CPU Space, with no dependency on an external inference endpoint.

> Documents live in an in-memory ChromaDB, so they're cleared when the Space restarts.
