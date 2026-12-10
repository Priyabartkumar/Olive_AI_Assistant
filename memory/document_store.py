import chromadb
from config import CHROMA_PERSIST_DIR, DOC_COLLECTION, DOC_TOP_K
from memory.embedder import get_encoder


class DocumentStore:
    """Vector store for ingested documents.

    Chunks are embedded with the shared MiniLM encoder and tagged with both the
    owning session and the source document name, so retrieval, listing and
    deletion are scoped to one session's own uploads.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        self._encoder = get_encoder()
        self._collection = self._client.get_or_create_collection(
            name=DOC_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def _scope(self, doc_name: str | None = None) -> dict:
        clause = {"session_id": self.session_id}
        if doc_name is None:
            return clause
        return {"$and": [clause, {"doc_name": doc_name}]}

    def add_chunks(self, doc_name: str, chunks: list[str]) -> int:
        if not chunks:
            return 0
        # Re-ingesting the same file replaces this session's old chunks first.
        self.delete_document(doc_name)
        # Session-prefixed ids keep two sessions' same-named uploads apart.
        ids = [
            f"{self.session_id}::{doc_name}::chunk_{i}" for i in range(len(chunks))
        ]
        metadatas = [
            {
                "session_id": self.session_id,
                "doc_name": doc_name,
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ]
        embeddings = self._encoder.encode(chunks).tolist()
        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(self, text: str, doc_name: str, top_k: int = DOC_TOP_K) -> list[dict]:
        """Retrieve the most relevant chunks from one of this session's documents."""
        embedding = self._encoder.encode(text).tolist()
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=self._scope(doc_name),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                hits.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
        return hits

    def list_documents(self) -> list[str]:
        data = self._collection.get(where=self._scope(), include=["metadatas"])
        names, seen = [], set()
        for meta in data["metadatas"]:
            name = meta.get("doc_name")
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        return sorted(names)

    def delete_document(self, doc_name: str):
        self._collection.delete(where=self._scope(doc_name))

    def chunk_count(self, doc_name: str) -> int:
        data = self._collection.get(where=self._scope(doc_name), include=[])
        return len(data["ids"])
