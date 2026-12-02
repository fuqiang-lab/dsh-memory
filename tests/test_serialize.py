"""Evidence serialization order (``memory_system.serialize``, paper §A.5).

The ordering is the part of the paper a reader actually feels, and it has one
observable guarantee worth pinning:

* **an anchor always precedes the context recovered through it**, because each
  component is emitted from its highest-utility root via BFS.

Everything else here is determinism: identical input must produce identical
output, or caching and diffs are meaningless.
"""

from __future__ import annotations

from memory_system.forest import ForestSelection, Relation
from memory_system.serialize import component_map, serialize


def _selection(nodes, edges) -> ForestSelection:
    return ForestSelection(nodes=list(nodes), edges=list(edges))


def test_single_node_serializes_as_its_own_root() -> None:
    sel = _selection(["a"], [])
    out = serialize(sel, utilities={"a": 0.8})
    assert [i.memory_id for i in out.items] == ["a"]
    assert out.roots == ["a"]
    assert out.components == 1
    assert out.items[0].depth == 0


def test_anchor_precedes_the_context_recovered_through_it() -> None:
    """The child must come after its anchor even though it arrived later in the pool."""
    sel = _selection(
        ["anchor", "child"],
        [Relation(a="anchor", b="child", role="corroboration", weight=0.8)],
    )
    out = serialize(
        sel,
        utilities={"anchor": 0.9, "child": 0.07},
        retrieval_order={"anchor": 0, "child": 1},
    )
    assert [i.memory_id for i in out.items] == ["anchor", "child"]
    assert out.items[0].depth == 0
    assert out.items[1].depth == 1
    assert out.items[1].via == ("anchor", "corroboration")


def test_components_are_ordered_by_root_utility() -> None:
    sel = _selection(
        ["a", "b", "c", "d"],
        [
            Relation(a="a", b="b", role="corroboration", weight=0.8),
            Relation(a="c", b="d", role="corroboration", weight=0.8),
        ],
    )
    out = serialize(
        sel, utilities={"a": 0.3, "b": 0.1, "c": 0.9, "d": 0.2}
    )
    assert out.roots == ["c", "a"]
    assert [i.memory_id for i in out.items] == ["c", "d", "a", "b"]


def test_breadth_first_within_a_component() -> None:
    """A grandchild is emitted after its sibling, not before it."""
    sel = _selection(
        ["r", "x", "y", "z"],
        [
            Relation(a="r", b="x", role="clarification", weight=0.7),
            Relation(a="r", b="y", role="clarification", weight=0.6),
            Relation(a="x", b="z", role="clarification", weight=0.6),
        ],
    )
    out = serialize(sel, utilities={"r": 0.9, "x": 0.5, "y": 0.4, "z": 0.3})
    order = [i.memory_id for i in out.items]
    assert order[0] == "r"
    assert order.index("x") < order.index("z")
    assert order.index("y") < order.index("z")
    depths = {i.memory_id: i.depth for i in out.items}
    assert depths["r"] == 0 and depths["x"] == 1 and depths["y"] == 1 and depths["z"] == 2


def test_ties_break_on_retrieval_order_then_id() -> None:
    sel = _selection(["b", "a"], [])
    out = serialize(sel, utilities={"a": 0.5, "b": 0.5}, retrieval_order={"b": 0, "a": 1})
    assert out.roots == ["b", "a"]
    # With no retrieval order at all, id decides.
    out2 = serialize(sel, utilities={"a": 0.5, "b": 0.5})
    assert out2.roots == ["a", "b"]


def test_every_selected_node_is_emitted_exactly_once() -> None:
    sel = _selection(
        ["a", "b", "c"],
        [Relation(a="a", b="b", role="corroboration", weight=0.8)],
    )
    out = serialize(sel, utilities={"a": 0.9, "b": 0.5, "c": 0.7})
    emitted = [i.memory_id for i in out.items]
    assert sorted(emitted) == ["a", "b", "c"]
    assert len(emitted) == len(set(emitted))
    assert [i.rank for i in out.items] == [1, 2, 3]


def test_empty_selection_is_empty() -> None:
    out = serialize(_selection([], []), utilities={})
    assert out.items == [] and out.components == 0 and out.roots == []


def test_component_map_ignores_edges_outside_the_selection() -> None:
    """A dangling edge (from a hand-built selection) must not join components."""
    sel = _selection(
        ["a", "b"],
        [Relation(a="a", b="ghost", role="corroboration", weight=0.8)],
    )
    groups = component_map(sel, expected=["a", "b"])
    assert groups["a"] == {"a"}
    assert groups["b"] == {"b"}


def test_serialization_is_deterministic() -> None:
    sel = _selection(
        ["a", "b", "c", "d"],
        [
            Relation(a="a", b="c", role="corroboration", weight=0.8),
            Relation(a="b", b="d", role="corroboration", weight=0.8),
        ],
    )
    first = serialize(sel, utilities={"a": 0.5, "b": 0.5, "c": 0.2, "d": 0.2}).to_dict()
    second = serialize(sel, utilities={"a": 0.5, "b": 0.5, "c": 0.2, "d": 0.2}).to_dict()
    assert first == second