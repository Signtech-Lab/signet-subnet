"""A binary Merkle tree, used to commit to data that cannot be published yet.

The held-out references are the subnet's core asset: publishing them ends their
usefulness, because the next round's clips are drawn from the same pool. But a
scoring record that cannot show what it scored against is not evidence of
anything — a validator could decide the references after seeing the outputs and
nobody could tell.

A Merkle root resolves that. The root is published at round freeze; it fixes
every reference without revealing one. When a clip finally rotates out of the
pool and can be disclosed, an inclusion proof shows that *that* reference is the
one the round committed to, in logarithmic space and without disclosing its
siblings.

Two details here are security-relevant rather than stylistic:

* **Leaves and interior nodes are hashed with different prefixes.** Without
  domain separation, an interior node can be presented as a leaf, and a proof
  for data that was never committed can be forged from a subtree.
* **An odd node is promoted, not duplicated.** Duplicating the last leaf makes
  two different leaf sets produce the same root, which is exactly the ambiguity
  a commitment is supposed to remove.
"""

from __future__ import annotations

import hashlib

_LEAF = b"\x00"
_NODE = b"\x01"


def leaf_hash(payload: bytes) -> bytes:
    return hashlib.sha256(_LEAF + payload).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE + left + right).digest()


def _levels(leaves: list[bytes]) -> list[list[bytes]]:
    """Every level of the tree, leaves first, root last."""
    if not leaves:
        raise ValueError("a Merkle tree needs at least one leaf")
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        current = levels[-1]
        nxt: list[bytes] = []
        for i in range(0, len(current) - 1, 2):
            nxt.append(_node_hash(current[i], current[i + 1]))
        if len(current) % 2:
            # Promoted, not duplicated: see the module docstring.
            nxt.append(current[-1])
        levels.append(nxt)
    return levels


def root(leaves: list[bytes]) -> bytes:
    return _levels(leaves)[-1][0]


def proof(leaves: list[bytes], index: int) -> list[tuple[str, str]]:
    """The sibling path proving ``leaves[index]`` is under the root.

    Each step is ``(side, hex_digest)`` where *side* says which side the sibling
    sits on, so a verifier can recombine without knowing the tree's shape.
    """
    if not 0 <= index < len(leaves):
        raise IndexError(f"leaf {index} out of range for {len(leaves)} leaves")

    path: list[tuple[str, str]] = []
    for level in _levels(leaves)[:-1]:
        if index == len(level) - 1 and len(level) % 2:
            # This node was promoted; it has no sibling at this level.
            index //= 2
            continue
        sibling = index + 1 if index % 2 == 0 else index - 1
        side = "right" if index % 2 == 0 else "left"
        path.append((side, level[sibling].hex()))
        index //= 2
    return path


def verify(leaf: bytes, path: list[tuple[str, str]], expected_root: bytes) -> bool:
    """Recompute the root from a leaf and its sibling path."""
    current = leaf
    for side, sibling_hex in path:
        sibling = bytes.fromhex(sibling_hex)
        if side == "right":
            current = _node_hash(current, sibling)
        elif side == "left":
            current = _node_hash(sibling, current)
        else:
            raise ValueError(f"unknown sibling side {side!r}")
    return current == expected_root
