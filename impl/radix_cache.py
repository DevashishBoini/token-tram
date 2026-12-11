"""Prefix cache: a radix tree over token ids that maps cached prefixes to KV pages.

Two requests that start with the same tokens (a system prompt, a shared document, an earlier turn of a
conversation) have the same keys and values for those positions. The tree remembers which pages of the
pool hold them, so a new request can take those pages instead of computing them again.

Structure. Every edge holds whole pages: a node stores `tokens` (a multiple of page_size token ids) and
`pages` (the pool pages that hold their keys and values, one per page_size tokens). The path from the
root to a node spells a token sequence, and the pages along it are the cache of that sequence. Children
are indexed by their first page of tokens, so two siblings never start with the same page. Only whole
pages are shared: a partly filled page belongs to one request, because it is still being written.

Operations.
  match(tokens)          longest cached prefix of tokens: the node it ends at, and its pages
  insert(tokens, pages)  store a sequence; pages the tree already has for those tokens are returned
  lock / unlock          a request holds a lock on its node, which counts every node up to the root,
                         so what a running request uses, and everything before it, cannot be evicted
  evict(n)               free n pages from the ends of unlocked branches, least recently used first

A node is split in the middle when a sequence agrees with only its first k pages. Splitting rewrites the
tree only; no page moves.

The tree owns the pages in it: the pool's free list never holds them, and they come back only through
evict().
"""

from __future__ import annotations

import heapq
import itertools


class Node:
    __slots__ = ("parent", "children", "tokens", "pages", "ref", "last_access")

    def __init__(self, parent: Node | None, tokens: tuple[int, ...], pages: list[int], tick: int):
        self.parent = parent
        self.children: dict[tuple[int, ...], Node] = {}  # first page of tokens -> child
        self.tokens = tokens
        self.pages = pages
        self.ref = 0  # locks that pass through this node
        self.last_access = tick


class RadixCache:
    def __init__(self, page_size: int):
        self.page_size = page_size
        self._clock = itertools.count(1)  # logical time: every access takes the next tick
        self.root = Node(None, (), [], 0)
        self.root.ref = 1  # the root is never evicted
        self._cached = self._locked = 0  # pages in the tree, and those of them under a lock

    def cached_pages(self) -> int:
        return self._cached

    def evictable_pages(self) -> int:
        """Pages no running request uses. A node with no lock has no locked descendant, so all of
        these can be evicted, from the ends of the branches inwards."""
        return self._cached - self._locked

    def _common_pages(self, node: Node, tokens: list[int], pos: int) -> int:
        """Whole pages of `node` that agree with tokens[pos:]."""
        size = self.page_size
        k = 0
        while k < len(node.pages) and pos + (k + 1) * size <= len(tokens):
            if node.tokens[k * size:(k + 1) * size] != tuple(tokens[pos + k * size:pos + (k + 1) * size]):
                break
            k += 1
        return k

    def _split(self, node: Node, k: int) -> Node:
        """Cut `node` after its first k pages. Returns the upper node (k pages); `node` keeps the rest."""
        size = self.page_size
        upper = Node(node.parent, node.tokens[:k * size], node.pages[:k], node.last_access)
        upper.ref = node.ref  # every lock that passed through the node passes through its upper part
        node.parent.children[upper.tokens[:size]] = upper
        node.tokens, node.pages, node.parent = node.tokens[k * size:], node.pages[k:], upper
        upper.children[node.tokens[:size]] = node
        return upper

    def match(self, tokens: list[int]) -> tuple[Node | None, list[int]]:
        """Longest cached prefix of `tokens`, in whole pages: the node it ends at, which is what to
        lock, and the pages that hold it. (None, []) when nothing matches. A match that ends inside a
        node splits it first, so the node returned ends exactly at the prefix."""
        size = self.page_size
        node, pos, pages = self.root, 0, []
        tick = next(self._clock)
        while pos + size <= len(tokens):
            child = node.children.get(tuple(tokens[pos:pos + size]))
            if child is None:
                break
            k = self._common_pages(child, tokens, pos)
            partial = k < len(child.pages)
            if partial:
                child = self._split(child, k)
            child.last_access = tick
            pages += child.pages
            pos += k * size
            node = child
            if partial:
                break
        return (node if pages else None), pages

    def insert(self, tokens: list[int], pages: list[int]) -> tuple[list[int], list[int], Node]:
        """Store `tokens` (whole pages) with the pages that hold them. Returns (final, unused, node):
        `final` is the page the tree holds for each position, `unused` the pages passed in that it did
        not take because it already had one for the same tokens (the caller frees them and switches to
        `final`), and `node` is where the sequence ends. Pages that were new now belong to the tree."""
        size = self.page_size
        assert len(tokens) == len(pages) * size, "insert whole pages only"
        node, pos = self.root, 0
        final: list[int] = []
        unused: list[int] = []
        tick = next(self._clock)
        while pos < len(tokens):
            key = tuple(tokens[pos:pos + size])
            child = node.children.get(key)
            if child is None:  # nothing cached from here: the rest of the sequence becomes a new node
                rest = pages[pos // size:]
                node.children[key] = node = Node(node, tuple(tokens[pos:]), list(rest), tick)
                self._cached += len(rest)
                final += rest
                break
            k = self._common_pages(child, tokens, pos)
            if k < len(child.pages):
                child = self._split(child, k)
            for ours, theirs in zip(child.pages, pages[pos // size:]):
                final.append(ours)
                if theirs != ours:
                    unused.append(theirs)
            child.last_access = tick
            pos += k * size
            node = child
        return final, unused, node

    def lock(self, node: Node | None) -> None:
        while node is not None:
            if node.ref == 0:
                self._locked += len(node.pages)
            node.ref += 1
            node = node.parent

    def unlock(self, node: Node | None) -> None:
        while node is not None:
            assert node.ref > 0, "unlock without a lock"
            node.ref -= 1
            if node.ref == 0:
                self._locked -= len(node.pages)
            node = node.parent

    def evict(self, n_pages: int) -> list[int]:
        """Free n_pages (or all that are unlocked, if fewer), taking the ends of unlocked branches,
        least recently used first. A node that loses its last child can go next. Returns the pages
        freed; the caller returns them to the pool."""
        freed: list[int] = []
        if n_pages <= 0:
            return freed
        leaves, stack = [], [self.root]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if not node.children and node.ref == 0:
                leaves.append((node.last_access, id(node), node))
        heapq.heapify(leaves)
        size = self.page_size
        while leaves and len(freed) < n_pages:
            _, _, leaf = heapq.heappop(leaves)
            take = min(len(leaf.pages), n_pages - len(freed))
            keep = len(leaf.pages) - take
            freed += leaf.pages[keep:]
            self._cached -= take
            if keep:  # only the end of it is needed
                leaf.pages, leaf.tokens = leaf.pages[:keep], leaf.tokens[:keep * size]
                continue
            parent = leaf.parent
            del parent.children[leaf.tokens[:size]]
            if not parent.children and parent.ref == 0:
                heapq.heappush(leaves, (parent.last_access, id(parent), parent))
        return freed
