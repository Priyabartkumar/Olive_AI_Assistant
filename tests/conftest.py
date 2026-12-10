"""Shared test helpers for the security regression suite."""
import ast
import datetime
import hashlib
import math
import os
import re
import sys
import time
import types
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEPLOYMENT_APP = REPO_ROOT / "deployment" / "app.py"


# ── A cheap, deterministic stand-in for the MiniLM encoder ───────────────────
class FakeEncoder:
    """Hashing encoder: same text -> same vector, no model download."""

    DIM = 16

    def encode(self, text):
        if isinstance(text, str):
            return np.array(self._vec(text), dtype=np.float32)
        return np.array([self._vec(t) for t in text], dtype=np.float32)

    def _vec(self, text):
        vec = [0.0] * self.DIM
        for token in re.findall(r"\w+", text.lower()):
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0], norm = 1.0, 1.0
        return [x / norm for x in vec]


@pytest.fixture
def fake_encoder():
    return FakeEncoder()


@pytest.fixture
def embed(fake_encoder):
    """The deployment app's module-level embed() helper, faked."""
    return lambda text: fake_encoder.encode(text).tolist()


@pytest.fixture
def isolated_chroma(tmp_path, monkeypatch, fake_encoder):
    """Point the local stores at a throwaway Chroma dir with a fake encoder."""
    import memory.document_store as document_store
    import memory.vector_store as vector_store

    for module in (vector_store, document_store):
        monkeypatch.setattr(module, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
        monkeypatch.setattr(module, "get_encoder", lambda: fake_encoder)
    return tmp_path


@pytest.fixture
def chroma_collection():
    """A real in-memory Chroma collection, for the deployment-app functions."""
    import chromadb

    client = chromadb.EphemeralClient()
    return lambda name: client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


# ── Loading pieces of deployment/app.py without importing it ────────────────
# Importing deployment/app.py downloads and loads Qwen and calls demo.launch(),
# so the tests exec only its pure top-level definitions: functions, classes and
# literal/re.compile constants. Side-effecting statements (model loading, the
# Chroma clients, the Gradio UI) are skipped, and the collections and embed()
# they would have built are injected by the caller instead.
def _only_re_compile_calls(node) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            is_re_compile = (
                isinstance(func, ast.Attribute)
                and func.attr == "compile"
                and isinstance(func.value, ast.Name)
                and func.value.id == "re"
            )
            if not is_re_compile:
                return False
    return True


def load_deployment(names, extra_globals=None):
    source = DEPLOYMENT_APP.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(DEPLOYMENT_APP))

    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            selected.append(node)
        elif isinstance(node, ast.Assign) and _only_re_compile_calls(node.value):
            selected.append(node)

    namespace = {
        "__name__": "deployment_app_subset",
        "ast": ast, "datetime": datetime, "math": math, "os": os,
        "re": re, "time": time, "uuid": uuid,
        "gr": types.SimpleNamespace(update=lambda **kwargs: ("gr.update", kwargs)),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]),
                 str(DEPLOYMENT_APP), "exec"), namespace)
    # Applied last so the fakes win over any real definition of the same name
    # (e.g. embed(), which would load MiniLM).
    namespace.update(extra_globals or {})

    missing = [name for name in names if name not in namespace]
    if missing:
        pytest.fail(f"deployment/app.py defines no {sorted(missing)}")
    return namespace


def deployment_source():
    return DEPLOYMENT_APP.read_text(encoding="utf-8")
