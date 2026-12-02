"""Evidence serialization (GraphMemix §A.5).

The forest is a set, but a reader consumes a sequence. The paper's ordering is
not cosmetic -- it is what makes the answer explainable:

1. Each component's **highest-utility node is its root**.
2. Components are ordered by **root utility**.
3. Within a component, **breadth-first** from the root.
4. Ties break on node utility, then on original retrieval order.

Read as a sentence: "here is the strongest thing we know, then the context that
came with it, then the next independent chain." A reader given the same nodes in
similarity order instead loses the anchor-first guarantee -- low-similarity
complementary evidence would arrive *before* the memory it completes.

Why BFS and not the forest's edge orientation: the optimizer produces an
undirected maximum-weight forest (an evidence chain is a set, not an arrow), so
the traversal direction is a serialization choice, and BFS from the root is the
one that puts an anchor before anything elaborated from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .forest import ForestSelection


@dataclass(slots=True)
class SerializedItem:
    """One memory as the reader sees it."""

    memory_id: str
    rank: int
    utility: float
    #: Position of the component in output order, 0-based.
    component: int
    #: 0 for a component root; otherwise the BFS depth from it.
    depth: int
    #: The edge this node was reached by, if any (``(anchor_id, role)``).
    via: tuple[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "rank": self.rank,
            "utility": round(self.utility, 6),
            "component": self.component,
            "depth": self.depth,
            "via": {"anchor_id": self.via[0], "role": self.via[1]} if self.via else None,
        }


@dataclass(slots=True)
class Serialization:
    items: list[SerializedItem] = field(default_factory=list)
    components: int = 0
    #: Root memory id per component, in output order.
    roots: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "components": self.components,
            "roots": list(self.roots),
            "items": [item.to_dict() for item in self.items],
        }


def component_map(
    selection: ForestSelection, *, expected: Iterable[str]
) -> dict[str, set[str]]:
    """Union-find over the selected edges -> ``{node: its component id set}``.

    The forest is acyclic by construction, so a plain BFS is enough; union-find
    is used anyway because it tolerates a caller handing in edges the solver did
    not produce (a hand-built selection in a test, a merged forest).
    """
    nodes = list(dict.fromkeys(list(selection.nodes) + list(expected)))
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in selection.edges:
        if edge.a not in parent or edge.b not in parent:
            continue
        ra, rb = find(edge.a), find(edge.b)
        if ra != rb:
            parent[ra] = rb

    groups: dict[str, set[str]] = {}
    for node in nodes:
        groups.setdefault(find(node), set()).add(node)
    return {node: groups[find(node)] for node in nodes}


def serialize(
    selection: ForestSelection,
    *,
    utilities: Mapping[str, float],
    roles: Mapping[tuple[str, str], str] | None = None,
    retrieval_order: Mapping[str, int] | None = None,
) -> Serialization:
    """Order a selected forest for reading (§A.5).

    ``utilities`` is ``p_i`` per node; ``roles`` maps an unordered node pair to
    the role of the edge joining them, so ``via`` can name the anchor and the
    claim it made. ``retrieval_order`` is the fallback tie-break, present because
    two memories can legitimately have identical utility and the output must
    still be deterministic.
    """
    nodes = list(dict.fromkeys(selection.nodes))
    if not nodes:
        return Serialization()

    utilities = {n: float(utilities.get(n, 0.0)) for n in nodes}
    order = retrieval_order or {}
    groups = component_map(selection, expected=nodes)

    # adjacency restricted to this forest
    adjacency: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes}
    for edge in selection.edges:
        lo, hi = (edge.a, edge.b) if edge.a <= edge.b else (edge.b, edge.a)
        role = (roles or {}).get((lo, hi), edge.role)
        if lo in adjacency and hi in adjacency:
            adjacency[lo].append((hi, role))
            adjacency[hi].append((lo, role))
    for links in adjacency.values():
        links.sort(key=lambda pair: (-utilities.get(pair[0], 0.0), pair[0]))

    # Group nodes by component. ``component_map`` already keys every node to its
    # own component; collapse those keys into one canonical member list.
    buckets: list[set[str]] = []
    index: dict[str, int] = {}
    for node in nodes:
        members = groups[node]
        bucket = index.get(node)
        if bucket is not None:
            buckets[bucket] |= members
            continue
        position = len(buckets)
        buckets.append(set(members))
        for member in members:
            index.setdefault(member, position)

    # Root = highest utility in the component; tie by retrieval order then id.
    def sort_key(mid: str) -> tuple[float, int, str]:
        return (-utilities.get(mid, 0.0), order.get(mid, 1 << 30), mid)

    component_roots: list[tuple[float, int, str, list[str]]] = []
    for members in buckets:
        live = [n for n in members if n in utilities]
        if not live:
            continue
        root = min(live, key=sort_key)
        component_roots.append(
            (-utilities.get(root, 0.0), order.get(root, 1 << 30), root, sorted(live))
        )
    component_roots.sort(key=lambda item: (item[0], item[1], item[2]))

    out = Serialization()
    rank = 0
    for component_index, (_, _, root, members) in enumerate(component_roots):
        out.roots.append(root)
        allowed = set(members)
        visited: set[str] = set()
        queue: list[tuple[str, int, tuple[str, str] | None]] = [(root, 0, None)]
        while queue:
            current, depth, via = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            rank += 1
            out.items.append(
                SerializedItem(
                    memory_id=current,
                    rank=rank,
                    utility=utilities.get(current, 0.0),
                    component=component_index,
                    depth=depth,
                    via=via,
                )
            )
            for neighbour, role in adjacency.get(current, ()):
                if neighbour in allowed and neighbour not in visited:
                    queue.append((neighbour, depth + 1, (current, role)))
        # A component with no edges still yields exactly one item; anything in
        # ``members`` not reached means the union-find and edge list disagreed,
        # so append rather than silently drop a selected memory.
        for leftover in sorted(allowed - visited, key=sort_key):
            visited.add(leftover)
            rank += 1
            out.items.append(
                SerializedItem(
                    memory_id=leftover,
                    rank=rank,
                    utility=utilities.get(leftover, 0.0),
                    component=component_index,
                    depth=0,
                    via=None,
                )
            )
    out.components = len(component_roots)
    return out