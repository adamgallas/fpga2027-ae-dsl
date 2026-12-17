"""E6M11 reductions for vpu_max. All inputs and selected values are raw words."""
from collections.abc import Sequence
from heapq import nlargest

from ...ir.vpu import MAX_TOPK
from ..e6.formats import require_word


_DEPTH = 32
_CHUNK = 8192


def _magnitude(word: int) -> int:
    # vpu_max compares the full sign-magnitude payload on its input port.
    mag = require_word(word) & 0x1FFFF
    if mag >> 11 == 63:
        raise ValueError("MAX cannot compare a reserved exponent")
    return mag


def _signed_key(word: int) -> int:
    magnitude = _magnitude(word)
    return -magnitude if word & 0x20000 else magnitude


def group_amax(words: Sequence[int], group: int = 64) -> tuple[int, ...]:
    """Emit one unsigned group magnitude per AMAX queue entry, including a tail."""
    if type(group) is not int or group < 1 or group & (group - 1):
        raise ValueError("AMAX group size must be a power of two")
    if not 1 <= len(words) <= min(_CHUNK, group * _DEPTH):
        raise ValueError("AMAX row must fit a single command and the 32-entry queue")
    return tuple(max(map(_magnitude, words[i:i + group])) for i in range(0, len(words), group))


def stable_topk(words: Sequence[int], k: int) -> tuple[tuple[int, int], ...]:
    """Rank E6 words independently of the lane's queue depth and expert ID width.

    Earlier IDs win ties, including signed zeros. Retain the original word
    of each winner, so that a winning -0 survives the comparison.
    """
    if type(k) is not int or not 1 <= k <= len(words):
        raise ValueError("expected 1 <= k <= number of scores")
    order = nlargest(k, range(len(words)), key=lambda i: _signed_key(words[i]))
    return tuple((words[i], i) for i in order)


def topk(words: Sequence[int], k: int = MAX_TOPK) -> tuple[tuple[int, int], ...]:
    """Return (word, expert id) pairs by rank. k is the synthesized TOPK size."""
    if type(k) is not int or not 1 <= k <= _DEPTH or k & (k - 1):
        raise ValueError("TOPK size must be a power of two in [1, 32]")
    if not k <= len(words) <= 256:
        raise ValueError("TOPK needs at least k values and eight-bit expert IDs")
    return stable_topk(words, k)


class ArgMax:
    """Running ARGMAX over vocabulary chunks, with first-wins comparison."""

    def __init__(self) -> None:
        self._best: int | None = None
        self._id = 0

    def clear(self) -> None:
        """Abandon the current vocabulary, as on VPU_CLEAR."""
        self._best = None

    def push(self, words: Sequence[int], base_id: int, *, last: bool) -> int | None:
        """Feed one chunk. In vocabulary order the first tie has the lowest ID."""
        if not 1 <= len(words) <= _CHUNK:
            raise ValueError("ARGMAX expects 1..8192 words per chunk")
        if type(base_id) is not int or not 0 <= base_id <= (1 << 24) - len(words):
            raise ValueError("ARGMAX IDs must fit in 24 bits")
        winner = max(range(len(words)), key=lambda i: _signed_key(words[i]))
        key = _signed_key(words[winner])
        if self._best is None or key > self._best:
            self._best, self._id = key, base_id + winner
        if last:
            self.clear()
            return self._id
        return None


def argmax(words: Sequence[int], base_id: int = 0) -> int:
    """Single-chunk ARGMAX with a global starting ID."""
    result = ArgMax().push(words, base_id, last=True)
    assert result is not None
    return result
