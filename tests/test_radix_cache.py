"""Prefix tree: matching, splitting, duplicates, locks and eviction. Pure Python, page size 2."""

import pytest

from impl.radix_cache import RadixCache

PS = 2


def seq(*pages: int) -> list[int]:
    """A token sequence of whole pages: page value v is the tokens [v, v]."""
    return [t for v in pages for t in (v, v)]


def test_empty_tree_matches_nothing():
    tree = RadixCache(PS)
    assert tree.match(seq(1, 2)) == (None, [])
    assert tree.cached_pages() == 0


def test_insert_then_match_the_whole_sequence_and_a_prefix():
    tree = RadixCache(PS)
    final, unused, node = tree.insert(seq(1, 2, 3), [10, 11, 12])
    assert final == [10, 11, 12] and unused == []
    assert tree.match(seq(1, 2, 3, 4)) == (node, [10, 11, 12])  # a longer query matches what is cached
    _, pages = tree.match(seq(1, 2))
    assert pages == [10, 11]
    assert tree.match(seq(9, 2)) == (None, [])  # the first page differs


def test_match_inside_a_node_splits_it_without_moving_pages():
    tree = RadixCache(PS)
    tree.insert(seq(1, 2, 3), [10, 11, 12])
    node, pages = tree.match(seq(1, 2, 7))
    assert pages == [10, 11] and node.pages == [10, 11]  # the node ends exactly at the match
    assert list(node.children.values())[0].pages == [12]
    assert tree.cached_pages() == 3


def test_diverging_sequences_share_their_common_pages():
    tree = RadixCache(PS)
    tree.insert(seq(1, 2, 3), [10, 11, 12])
    final, unused, _ = tree.insert(seq(1, 2, 8), [20, 21, 22])
    assert final == [10, 11, 22]  # the first two pages come from the tree
    assert unused == [20, 21]  # the caller's copies of them are duplicates
    assert tree.cached_pages() == 4
    assert tree.match(seq(1, 2, 8))[1] == [10, 11, 22]
    assert tree.match(seq(1, 2, 3))[1] == [10, 11, 12]


def test_inserting_the_same_pages_again_is_not_a_duplicate():
    """A request that borrowed pages from the tree inserts them back with the same ids."""
    tree = RadixCache(PS)
    tree.insert(seq(1, 2), [10, 11])
    final, unused, _ = tree.insert(seq(1, 2, 3), [10, 11, 12])
    assert final == [10, 11, 12] and unused == []


def test_lock_covers_ancestors_and_blocks_eviction():
    tree = RadixCache(PS)
    _, _, a = tree.insert(seq(1, 2, 3), [10, 11, 12])
    tree.insert(seq(1, 2, 8), [10, 11, 22])  # splits: [1,2] then [3] and [8]
    node, _ = tree.match(seq(1, 2, 3))
    tree.lock(node)
    assert tree.evictable_pages() == 1  # only the [8] leaf is free to go
    assert tree.evict(10) == [22]
    tree.unlock(node)
    assert sorted(tree.evict(10)) == [10, 11, 12]  # the leaf first, then its parent became a leaf
    assert tree.cached_pages() == 0


def test_split_keeps_the_lock_count_of_the_node_it_cuts():
    tree = RadixCache(PS)
    _, _, node = tree.insert(seq(1, 2, 3), [10, 11, 12])
    tree.lock(node)
    tree.match(seq(1, 2, 9))  # splits the locked node
    assert tree.evictable_pages() == 0
    assert tree.evict(5) == []
    tree.unlock(node)  # the path now goes through the upper part too, and all counts return to zero
    assert tree.evictable_pages() == 3


def test_eviction_takes_the_least_recently_used_leaf():
    tree = RadixCache(PS)
    tree.insert(seq(1), [10])
    tree.insert(seq(2), [11])
    tree.insert(seq(3), [12])
    tree.match(seq(1))  # touch page 10: now 11 is the oldest
    assert tree.evict(1) == [11]
    assert tree.evict(1) == [12]
    assert tree.evict(1) == [10]
    assert tree.evict(1) == []


def test_unlock_without_lock_is_an_error():
    tree = RadixCache(PS)
    _, _, node = tree.insert(seq(1), [10])
    with pytest.raises(AssertionError):
        tree.unlock(node)


def test_insert_needs_whole_pages():
    with pytest.raises(AssertionError):
        RadixCache(PS).insert([1, 1, 2], [10, 11])


def test_page_counts_follow_inserts_splits_locks_and_eviction():
    tree = RadixCache(PS)
    _, _, node = tree.insert(seq(1, 2, 3), [10, 11, 12])
    tree.lock(node)
    tree.insert(seq(1, 7), [10, 20])  # splits the locked node
    tree.insert(seq(5), [30])
    assert tree.cached_pages() == 5 and tree.evictable_pages() == 2
    assert sorted(tree.evict(99)) == [20, 30]
    assert tree.cached_pages() == 3 and tree.evictable_pages() == 0
    tree.unlock(node)
    assert tree.evictable_pages() == 3
