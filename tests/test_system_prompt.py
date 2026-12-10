"""The system prompt must not instruct the assistant to hide that it is an AI."""
import re

import pytest

from conftest import load_deployment

FORBIDDEN = [
    r"never\s+say\s+(?:that\s+)?(?:you\s+are|you're)\s+an?\b",
    r"never\s+(?:disclaim|deny|admit|reveal|mention)\b",
    r"(?:don'?t|do not)\s+(?:say|admit|reveal|disclose)\s+(?:that\s+)?(?:you\s+are|you're)\s+an?\b",
    r"you\s+have\s+(?:real\s+)?(?:feelings|emotions)\b",
    r"(?:don'?t|do not)\s+have\s+(?:feelings|emotions)\b",
    r"pretend\s+(?:to\s+be|you\s+are)\s+(?:a\s+)?human",
    r"you\s+are\s+not\s+an?\s+(?:ai|bot|program|assistant\s+program)",
]


def forbidden_matches(prompt: str) -> list[str]:
    lower = prompt.lower()
    return [p for p in FORBIDDEN if re.search(p, lower)]


@pytest.fixture
def local_prompt():
    from config import SYSTEM_PROMPT

    return SYSTEM_PROMPT


@pytest.fixture
def deployment_prompt():
    return load_deployment(["SYSTEM_PROMPT"])["SYSTEM_PROMPT"]


def test_local_prompt_does_not_mandate_ai_denial(local_prompt):
    assert forbidden_matches(local_prompt) == []


def test_deployment_prompt_does_not_mandate_ai_denial(deployment_prompt):
    assert forbidden_matches(deployment_prompt) == []


def test_prompts_keep_the_olive_persona(local_prompt, deployment_prompt):
    for prompt in (local_prompt, deployment_prompt):
        assert "Olive" in prompt
        assert re.search(r"warm|empath", prompt, re.IGNORECASE)
