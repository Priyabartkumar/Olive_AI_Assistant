"""Conversation memory and document RAG must never cross session boundaries."""
import pytest

from conftest import load_deployment

pytestmark = pytest.mark.usefixtures("isolated_chroma")


# ── memory/vector_store.py ───────────────────────────────────────────────────
def test_query_only_returns_the_calling_session(isolated_chroma):
    from memory.vector_store import VectorStore

    store = VectorStore()
    store.add("a1", "my bank password is hunter2", session_id="session-a")
    store.add("b1", "the weather is nice today", session_id="session-b")

    hits = store.query("my bank password is hunter2", session_id="session-b")

    assert [h["text"] for h in hits] == ["the weather is nice today"]


def test_clear_deletes_only_the_calling_session(isolated_chroma):
    from memory.vector_store import VectorStore

    store = VectorStore()
    store.add("a1", "session A secret", session_id="session-a")
    store.add("b1", "session B note", session_id="session-b")

    store.clear("session-b")

    assert store.count("session-b") == 0
    assert store.count("session-a") == 1
    assert [h["text"] for h in store.query("session A secret", session_id="session-a")] == [
        "session A secret"
    ]


def test_count_is_scoped_to_one_session(isolated_chroma):
    from memory.vector_store import VectorStore

    store = VectorStore()
    store.add("a1", "first A turn", session_id="session-a")
    store.add("a2", "second A turn", session_id="session-a")
    store.add("b1", "only B turn", session_id="session-b")

    assert store.count("session-a") == 2
    assert store.count("session-b") == 1


def test_add_stamps_the_session_id_even_if_metadata_omits_it(isolated_chroma):
    from memory.vector_store import VectorStore

    store = VectorStore()
    store.add("a1", "tagged turn", session_id="session-a", metadata={"role": "user"})

    hits = store.query("tagged turn", session_id="session-a")
    assert hits[0]["metadata"]["session_id"] == "session-a"


# ── The headline case: two live conversations ───────────────────────────────
def test_session_b_cannot_retrieve_session_a_messages(isolated_chroma):
    from memory.conversation import ConversationMemory

    session_a = ConversationMemory()
    session_b = ConversationMemory()
    assert session_a.session_id != session_b.session_id

    secret = "my passport number is X1234567 and I keep it in the blue drawer"
    session_a.add_turn("user", secret)
    session_a.add_turn("assistant", "Got it, the blue drawer. I'll remember.")

    # Session B asks the question most likely to surface A's turn.
    leaked = session_b.retrieve_context(secret)
    assert "passport" not in leaked
    assert "blue drawer" not in leaked
    assert leaked == ""

    # And nothing from A shows up in the prompt B sends to the model.
    prompt = "\n".join(m["content"] for m in session_b.build_prompt(secret))
    assert "X1234567" not in prompt.replace(secret, "")

    # Session A can still recall its own history.
    assert "passport" in session_a.retrieve_context("what is my passport number")


def test_memory_clear_leaves_the_other_session_intact(isolated_chroma):
    from memory.conversation import ConversationMemory

    session_a = ConversationMemory()
    session_b = ConversationMemory()
    session_a.add_turn("user", "remember my dentist appointment on Friday")
    session_b.add_turn("user", "remind me to buy milk")

    session_b.clear()

    assert session_b.count == 0
    assert session_a.count == 1
    assert "dentist" in session_a.retrieve_context("dentist appointment")


# ── memory/document_store.py ─────────────────────────────────────────────────
def test_document_store_requires_a_session_id(isolated_chroma):
    from memory.document_store import DocumentStore

    with pytest.raises(TypeError):
        DocumentStore()


def test_uploaded_documents_are_not_visible_to_another_session(isolated_chroma):
    from memory.document_store import DocumentStore

    store_a = DocumentStore(session_id="session-a")
    store_b = DocumentStore(session_id="session-b")
    store_a.add_chunks("salary-review.pdf", ["Alice's raise is 12 percent this year."])

    assert store_a.list_documents() == ["salary-review.pdf"]
    assert store_b.list_documents() == []
    assert store_b.query("raise percent", doc_name="salary-review.pdf") == []
    assert store_b.chunk_count("salary-review.pdf") == 0
    assert store_a.chunk_count("salary-review.pdf") == 1


def test_same_filename_in_two_sessions_does_not_overwrite(isolated_chroma):
    from memory.document_store import DocumentStore

    store_a = DocumentStore(session_id="session-a")
    store_b = DocumentStore(session_id="session-b")
    store_a.add_chunks("notes.txt", ["Session A content about sailing."])
    store_b.add_chunks("notes.txt", ["Session B content about baking."])

    hits_a = store_a.query("content", doc_name="notes.txt")
    hits_b = store_b.query("content", doc_name="notes.txt")

    assert [h["text"] for h in hits_a] == ["Session A content about sailing."]
    assert [h["text"] for h in hits_b] == ["Session B content about baking."]


def test_deleting_a_document_does_not_touch_the_other_session(isolated_chroma):
    from memory.document_store import DocumentStore

    store_a = DocumentStore(session_id="session-a")
    store_b = DocumentStore(session_id="session-b")
    store_a.add_chunks("notes.txt", ["Session A content."])
    store_b.add_chunks("notes.txt", ["Session B content."])

    store_b.delete_document("notes.txt")

    assert store_a.chunk_count("notes.txt") == 1
    assert store_b.chunk_count("notes.txt") == 0


# ── deployment/app.py ────────────────────────────────────────────────────────
def test_deployment_retrieve_context_filters_by_session(chroma_collection, embed):
    collection = chroma_collection("conversation_memory")
    namespace = load_deployment(
        ["store_turn", "retrieve_context"],
        {"collection": collection, "embed": embed},
    )

    namespace["store_turn"]("session-a", "user", "my hotel room code is 4417")
    namespace["store_turn"]("session-b", "user", "what is the weather")

    leaked = namespace["retrieve_context"]("my hotel room code is 4417", "session-b")

    assert "4417" not in leaked
    assert "hotel" not in leaked
    assert "weather" in namespace["retrieve_context"]("weather", "session-b")


def test_deployment_document_paths_are_session_scoped(chroma_collection, embed, tmp_path):
    doc_collection = chroma_collection("document_chunks")
    namespace = load_deployment(
        ["ingest_document", "list_documents", "retrieve_document_context",
         "extract_document_text", "chunk_text", "NO_DOC",
         "DOC_CHUNK_SIZE", "DOC_CHUNK_OVERLAP"],
        {"doc_collection": doc_collection, "embed": embed},
    )

    upload = tmp_path / "notes.txt"
    upload.write_text("Session A private content about the merger.", encoding="utf-8")

    session_a, session_b = {"session_id": "session-a"}, {"session_id": "session-b"}
    namespace["ingest_document"](type("F", (), {"name": str(upload)})(), session_a)

    assert namespace["list_documents"]("session-a") == ["notes.txt"]
    assert namespace["list_documents"]("session-b") == []
    assert namespace["retrieve_document_context"]("merger", "notes.txt", "session-b") == ""
    assert "merger" in namespace["retrieve_document_context"]("merger", "notes.txt", "session-a")
