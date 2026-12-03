"""Prefix cache: a radix tree over token ids that maps cached prefixes to KV pages.

Two requests that start with the same tokens (a system prompt, a shared document, an earlier turn
of the conversation) have the same keys and values for those positions. The tree remembers which
pages of the pool hold them, so a new request can take those pages instead of computing them again.

Structure. Every edge holds whole pages: a node stores `tokens` (a multiple of page_size token ids)
and `pages` (the pool pages that hold their keys and values, one per page_size tokens). The path from
the root to a node spells a token sequence, and the pages along it are the cache of that sequence.
Children are indexed by the first page of tokens, so two siblings never start with the same page.
Only whole pages are shared: a partly filled page belongs to one request, because it is still written.

Operations.
  match(tokens)    longest cached prefix of tokens: its pages and the node it ends at.
  insert(tokens, pages)  store a sequence. Where the tree already has a page for a position the
                   caller's page is a duplicate and is returned to be freed.
  lock / unlock    a request in use holds a lock on its node. The lock counts every node from there
                   up to the root, so a locked node and all of its ancestors cannot be evicted.
  evict(n)         free at least n pages by removing unlocked leaves, least recently used first.

A node can be split in the middle: if a new sequence agrees with the first k pages of a node and then
differs, the node becomes a node of k pages with the rest as its child. Splitting rewrites the
tree only; no page moves. The new upper node starts with the lock count of the node it was cut from,
since every lock that passed through the node also passes through its upper part.

The tree owns the pages in it. The pool's free list never holds them, and the tree hands them back
only through evict().
"""

from __future__ import annotations

import heapq
import itertools
from typing import Optional


class Node:
    __slots__ = ("parent", "children", "tokens", "pages", "ref", "last_access")

    def __init__(self, parent: Optional[Node], tokens: tuple[int, ...], pages: list[int], tick: int):
        self.parent = parent
        self.children: dict[tuple[int, ...], Node] = {}  # first page of tokens -> child
        self.tokens = tokens
        self.pages = pages
        self.ref = 0  # locks that pass through this node
        self.last_access = tick

    @property
    def is_leaf(self) -> bool:
        return not self.children


class RadixCache:
    def __init__(self, page_size: int):
        self.page_size = page_size
        self._clock = itertools.count(1)  # logical time: every access takes the next tick
        self.root = Node(None, (), [], 0)
        self.root.ref = 1  # the root is never evicted
        self._cached = 0  # pages in the tree
        self._locked = 0  # of those, pages in nodes with a lock

    # ----- lookup -----

    def _common_pages(self, node: Node, tokens: list[int], pos: int) -> int:
        """Whole pages of `node` that agree with tokens[pos:]."""
        ps = self.page_size
        k = 0
        while k < len(node.pages) and pos + (k + 1) * ps <= len(tokens):
            if node.tokens[k * ps:(k + 1) * ps] != tuple(tokens[pos + k * ps:pos + (k + 1) * ps]):
                break
            k += 1
        return k

    def _split(self, node: Node, k: int) -> Node:
        """Cut `node` after its first k pages. Returns the upper node (k pages); `node` keeps the rest."""
        ps = self.page_size
        upper = Node(node.parent, node.tokens[:k * ps], node.pages[:k], node.last_access)
        upper.ref = node.ref
        node.parent.children[upper.tokens[:ps]] = upper
        node.tokens = node.tokens[k * ps:]
        node.pages = node.pages[k:]
        node.parent = upper
        upper.children[node.tokens[:ps]] = node
        return upper

    def match(self, tokens: list[int]) -> tuple[Optional[Node], list[int]]:
        """Longest cached prefix of `tokens` (whole pages only).

        Returns (node, pages): the node the prefix ends at, which is what to lock, and the pages that
        hold it. (None, []) when nothing matches. A match that ends inside a node splits it first, so
        the returned node ends exactly at the prefix.
        """
        ps = self.page_size
        node, pos, pages = self.root, 0, []
        tick = next(self._clock)
        while pos + ps <= len(tokens):
            child = node.children.get(tuple(tokens[pos:pos + ps]))
            if child is None:
                break
            k = self._common_pages(child, tokens, pos)
            if k < len(child.pages):
                child = self._split(child, k)
            child.last_access = tick
            pages += child.pages
            pos += k * ps
            node = child
            if k < len(child.pages) or pos >= len(tokens):
                break
        return (node if pages else None), pages

    # ----- insertion -----

    def insert(self, tokens: list[int], pages: list[int]) -> tuple[list[int], list[int], Node]:
        """Store `tokens` (a multiple of page_size long) with the pages that hold them.

        Returns (final, unused, node):
          final   the page for every position of the sequence as the tree holds it. It equals `pages`
                  except where the tree already had a different page for that position.
          unused  the pages passed in that the tree did not take, because it already held a page for
                  the same tokens. The caller frees them and switches to `final`.
          node    where the sequence ends, which is what to lock.
        Pages passed in that were new become owned by the tree.
        """
        ps = self.page_size
        assert len(tokens) == len(pages) * ps, "insert whole pages only"
        node, pos = self.root, 0
        final: list[int] = []
        unused: list[int] = []
        tick = next(self._clock)
        while pos < len(tokens):
            key = tuple(tokens[pos:pos + ps])
            child = node.children.get(key)
            if child is None:  # nothing cached from here: the rest of the sequence becomes a new node
                rest = pages[pos // ps:]
                child = Node(node, tuple(tokens[pos:]), list(rest), tick)
                node.children[key] = child
                self._cached += len(rest)
                final += rest
                node = child
                break
            k = self._common_pages(child, tokens, pos)
            if k < len(child.pages):
                child = self._split(child, k)
            for i in range(k):
                theirs = pages[pos // ps + i]
                ours = child.pages[i]
                final.append(ours)
                if theirs != ours:
                    unused.append(theirs)
            child.last_access = tick
            pos += k * ps
            node = child
        return final, unused, node

    # ----- locks -----

    def lock(self, node: Optional[Node]) -> None:
        while node is not None:
            if node.ref == 0:
                self._locked += len(node.pages)
            node.ref += 1
            node = node.parent

    def unlock(self, node: Optional[Node]) -> None:
        while node is not None:
            assert node.ref > 0, "unlock without a lock"
            node.ref -= 1
            if node.ref == 0:
                self._locked -= len(node.pages)
            node = node.parent

    # ----- eviction -----

    def evictable_pages(self) -> int:
        """Pages no running request holds. A node with no lock has no locked descendant (a lock
        covers all ancestors), so all of these can be evicted, leaves first."""
        return self._cached - self._locked

    def cached_pages(self) -> int:
        return self._cached

    def _unlocked_leaves(self) -> list[Node]:
        leaves, stack = [], list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
            elif node.ref == 0:
                leaves.append(node)
        return leaves

    def evict(self, n_pages: int) -> list[int]:
        """Remove unlocked leaves, least recently used first, until at least n_pages are freed (or no
        unlocked leaf is left). Returns the freed pages; the caller returns them to the pool.
        A parent that loses its last child becomes a leaf and can go next.

        One walk collects the leaves into a heap: O(nodes + k log nodes) for k leaves removed."""
        if n_pages <= 0:
            return []
        order = itertools.count()  # breaks ties between equal access times
        heap = [(leaf.last_access, next(order), leaf) for leaf in self._unlocked_leaves()]
        heapq.heapify(heap)
        freed: list[int] = []
        while heap and len(freed) < n_pages:
            _, _, leaf = heapq.heappop(heap)
            parent = leaf.parent
            del parent.children[leaf.tokens[:self.page_size]]
            self._cached -= len(leaf.pages)
            freed += leaf.pages
            if parent is not self.root and not parent.children and parent.ref == 0:
                heapq.heappush(heap, (parent.last_access, next(order), parent))
        return freed
