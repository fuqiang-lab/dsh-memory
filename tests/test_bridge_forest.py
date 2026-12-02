"""Bridge contract for forest recall (``memory.recall``).

The original defect this suite guards against was invisible from the Python
side: ``SearchOptions.forest`` existed and worked, but nothing on the bridge
carried the flag, so the selector never ran. These tests pin the wire contract
from the *outside* -- through ``handle()`` with a payload shaped like the one
the plugin actually sends.
"""

from __future__ import annotations

import pytest

from memory_system.bridge import handle


@pytest.fixture()
def home(tmp_path):
    path = str(tmp_path / "memory")
    for summary, session in [
        ("the deployment target for billing is the eu-west cluster", "s1"),
        ("the rollback runbook lives in ops section seven", "s1"),
        ("billing deployment notes number one", None),
        ("billing deployment notes number two", None),
    ]:
        reply = handle(
            {
                "id": "w",
                "command": "memory.remember",
                "payload": {
                    "home": path,
                    "project_id": "p",
                    "summary": summary,
                    "importance": 0.9,
                    "event_type": "fact",
                    **({"session_key": session} if session else {}),
                },
            }
        )
        assert reply["ok"], reply.get("error")
    return path


def _recall(home: str, **payload) -> dict:
    reply = handle(
        {
            "id": "t",
            "command": "memory.recall",
            "payload": {"home": home, "project_id": "p", "query": "billing deployment target", **payload},
        }
    )
    assert reply["ok"], reply.get("error")
    # ``memory.recall`` answers ``{"result": {SearchResult}, "project_id": ...}``.
    return reply["result"]["result"]


def test_recall_uses_the_forest_by_default(home):
    """No ``forest`` key in the payload must still select a forest."""
    result = _recall(home, k_l2=3, k_l3=0)
    assert result["forest"] is not None
    assert result["forest"]["components"] >= 1
    assert result["forest"]["candidates"] >= 1


def test_forest_flag_in_the_payload_is_honoured(home):
    """``forest=false`` must reach the selector instead of being dropped."""
    result = _recall(home, k_l2=3, k_l3=0, forest=False)
    assert result["forest"] is None


def test_legacy_topk_is_reachable_for_comparison(home):
    result = _recall(home, k_l2=2, k_l3=0, legacy_topk=True)
    assert result["forest"] is None
    assert len(result["episodes"]) <= 2


def test_forest_k_bounds_the_selection(home):
    result = _recall(home, forest_k=1, k_l3=0)
    assert result["forest"]["k"] == 1
    assert result["forest"]["selected"] == 1


def test_each_episode_carries_its_forest_provenance(home):
    result = _recall(home, k_l2=4, k_l3=0)
    assert result["episodes"]
    for item in result["episodes"]:
        assert "utility" in item
        assert "component" in item
        assert "depth" in item
        assert "via_anchor" in item
        assert "via_role" in item
    # Exactly one root per component is serialized at depth 0.
    roots = [e for e in result["episodes"] if e["depth"] == 0]
    assert len(roots) == result["forest"]["components"]


def test_report_is_json_serializable(home):
    """The bridge must be able to put the report on the wire."""
    import json

    result = _recall(home, k_l2=4, k_l3=0)
    encoded = json.dumps(result, ensure_ascii=False)
    assert "forest" in encoded and "roots" in encoded