import chromadb
from config import CHROMA_COLLECTION, CHROMA_PERSIST_DIR
from memory.embedder import get_encoder


class VectorStore:
    """Conversation-turn vector store.

    Every record is tagged with its session_id, and every read, count and
    delete is filtered by session_id, so one session can never see another's
    turns even though they share a collection.
    """

    def __init__(self, collection_name: str = CHROMA_COLLECTION):
        self._client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        self._encoder = get_encoder()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, doc_id: str, text: str, session_id: str, metadata: dict | None = None):
        embedding = self._encoder.encode(text).tolist()
        meta = dict(metadata or {})
        meta["session_id"] = session_id  # never storable without a session tag
        self._collection.upsert(
            ids=[doc_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[meta],
        )

    def query(self, text: str, session_id: str, top_k: int = 5) -> list[dict]:
        embedding = self._encoder.encode(text).tolist()
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where={"session_id": session_id},
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                hits.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
        return hits

    def clear(self, session_id: str):
        """Delete this session's turns only — never the whole collection."""
        self._collection.delete(where={"session_id": session_id})

    def count(self, session_id: str) -> int:
        data = self._collection.get(where={"session_id": session_id}, include=[])
        return len(data["ids"])
