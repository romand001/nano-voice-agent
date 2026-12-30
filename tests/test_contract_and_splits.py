"""Tests for pure-stdlib contract tokenization, zero-leakage cluster splits, and provenance guards."""

from __future__ import annotations

import pytest

from nano_voice_agent.contract.contract import (
    GATE_LABELS,
    NONE_ENTITY_ID,
    decide_gate_action,
    format_entity_text,
    select_entities_from_probs,
)
from nano_voice_agent.contract.splits import categorize_episode, fuzzy_canonical_command
from nano_voice_agent.contract.tokenizer import (
    extract_command_tokens,
    extract_command_words,
    format_clause,
    strip_wake_prefix,
)
from nano_voice_agent.training.provenance import enforce_clean_provenance, is_disallowed_provider
from nano_voice_agent.training.trigger.splits import assign_group_splits, filter_clean_provenance


def test_configurable_wake_stripping_and_itn_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WAKE_WORDS", "assistant,computer,nova")
    assert strip_wake_prefix("Hey Assistant, set kitchen to 50% at 6:30 p.m.") == "set kitchen to 50% at 6:30 p.m."
    assert strip_wake_prefix("Nova, dim the office lamp?") == "dim the office lamp?"

    surf, norm, punct = extract_command_tokens("Computer, is the patio camera on?")
    assert surf == ["is", "the", "patio", "camera", "on"]
    assert punct[-1] == "?"
    assert format_clause(surf, punct) == "is the patio camera on?"

    surf2, _ = extract_command_words("set brightness to 75% and temp to 2700k")
    assert "75%" in surf2


def test_contract_gate_and_multi_entity_selection() -> None:
    assert len(GATE_LABELS) == 5
    assert "execute_now" in GATE_LABELS
    assert "accidental" in GATE_LABELS
    assert format_entity_text("light.office_desk_lamp", "Office Desk Lamp", "light", "Office").startswith("Office Desk Lamp")

    action, conf = decide_gate_action(
        [0.05, 0.90, 0.02, 0.02, 0.01],
        turn_end=False,
        stream_threshold=0.80,
        turn_end_threshold=0.35,
    )
    assert action == "execute_now"
    assert conf == pytest.approx(0.90)

    selected = select_entities_from_probs(
        [("light.a", 0.91), ("light.b", 0.78)],
        none_prob=0.05,
        entity_threshold=0.50,
        none_threshold=0.50,
    )
    assert [eid for eid, _ in selected] == ["light.a", "light.b"]


def test_fuzzy_canonicalization_and_zero_leakage_splits() -> None:
    k1 = fuzzy_canonical_command("Hey Assistant, could you please turn on the kitchen lights?")
    k2 = fuzzy_canonical_command("turn on kitchen lights please")
    assert k1 == k2

    dom, pat = categorize_episode(
        "turn on the office desk lamp",
        oracle_steps=[{"op": "set_state", "entity_id": "light.office_desk_lamp"}],
    )
    assert dom == "light"
    assert pat == "direct"

    rows = [
        {"command": f"turn on room {i} lamp", "cluster_key": f"cluster_{i // 2}", "category": "light"}
        for i in range(40)
    ]
    splits = assign_group_splits(rows, val_frac=0.15, test_frac=0.15, seed=7)
    train_c = {r["cluster_key"] for r in splits["train"]}
    val_c = {r["cluster_key"] for r in splits["val"]}
    test_c = {r["cluster_key"] for r in splits["test"]}
    assert train_c.isdisjoint(val_c)
    assert train_c.isdisjoint(test_c)
    assert val_c.isdisjoint(test_c)


def test_provenance_guard_blocks_external_llm_outputs() -> None:
    assert is_disallowed_provider("claude-3-sonnet")
    assert is_disallowed_provider("openai/gpt-4o")
    assert not is_disallowed_provider("synthetic")

    clean = [{"provider": "synthetic"}, {"provider": "local"}]
    enforce_clean_provenance(clean)

    with pytest.raises(ValueError, match="Provenance violation"):
        enforce_clean_provenance([{"provider": "anthropic-sonnet"}])

    kept, dropped = filter_clean_provenance([{"provider": "synthetic"}, {"provider": "claude"}, {"provider": "local"}])
    assert len(kept) == 2
    assert dropped == 1
