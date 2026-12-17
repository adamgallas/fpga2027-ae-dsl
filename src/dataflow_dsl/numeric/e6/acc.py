"""Tracked-reference E6M11 row accumulator and the RR scalar path.

Only the accumulator needs a clock here. The exponent window chosen for the
next term depends on which earlier additions have reached the feedback tap.
Model one command per instance, including its epsilon and drain clocks.
"""
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.vpu import AccMode as AccMode
from .formats import convert_checked, require_word, shift_rne
from .rr import reciprocal, rsqrt


# The three mode-specific EPS parameters in vpu_lane_dp default to 2^-20.
_DEFAULT_EPS = 11 << 11
_MAX_LENGTH = 8192
_STEP = 4  # Anchor units are four binary exponents.
_ANCHOR_MIN = -16


class _Term(NamedTuple):
    aligned: int
    rebase: int
    anchor: int
    last: bool


class Accumulator:
    """One e6_acc row. step() returns the output word on its valid edge.

    The last input triggers an automatic extra beat for enabled epsilon.
    Four edges, including the last beat, produce the result. After asserting
    last, call finish() or clock bubbles to drain. error qualifies a nonzero
    result flushed at underflow or saturated at overflow.
    """

    def __init__(
        self, mode: AccMode, *, eps: int = _DEFAULT_EPS, guard_w: int = 6,
    ) -> None:
        if not isinstance(mode, AccMode):
            raise TypeError("accumulator needs an AccMode")
        if type(guard_w) is not int or not 4 <= guard_w <= 12:
            raise ValueError("ACC guard width must be in [4, 12]")
        eps = require_word(eps)
        if eps >= (63 << 11):
            raise ValueError("epsilon must be a nonnegative E6M11 magnitude")
        self._mode = mode
        self._eps = eps if mode != AccMode.SUM else 0
        self._term_w = 17 + guard_w
        self._count = 0
        self._offset = 0
        self._anchor = _ANCHOR_MIN
        self._sum_anchor = _ANCHOR_MIN
        self._sum = 0
        self._term: _Term | None = None
        self._aligned: _Term | None = None
        self._closed = False
        self._inject = False
        self._normalizing = False
        self._result: int | None = None
        self.error = False

    def _plan(self, word: int, top: int, last: bool) -> _Term:
        # The first three valid beats cannot raise the anchor from feedback.
        # The two delayed slots below preserve the distinction between time
        # elapsed and number of valid terms accepted.
        crowded = self._sum >= 1 << self._term_w
        raise_window = self._count >= 3 and crowded and self._sum_anchor == self._anchor
        anchor = self._anchor + int(raise_window)
        zero = (word >> 11) & 63 == 0
        if not zero:
            anchor = max(anchor, (top + _STEP - 1) // _STEP)
        delta = anchor - self._anchor
        self._anchor = anchor

        # The datapath shifts the old sum down, without rounding, or
        # discards it altogether when the two-bit rebase count overflows.
        rebase = self._term_w + 3 if delta >= 4 else _STEP * delta
        # Keep the 12-bit significand and its five low padding bits, then
        # guard bits. Alignment rounds the individual term once, to even.
        significand = 0 if zero else 2048 | (word & 2047)
        distance = _STEP * anchor - top
        aligned = shift_rne(significand << (self._term_w - 12), distance)
        return _Term(aligned, rebase, anchor, last)

    def _normalize(self) -> int:
        # The binary point is just below the term's leading bit. As in
        # e6_convert, apply the output exponent limits *after* rounding.
        unit = _STEP * self._sum_anchor + self._offset - (self._term_w - 1)
        word, self.error = convert_checked(self._sum, unit)
        return word

    def step(self, *, valid: bool, data: int = 0, last: bool = False) -> int | None:
        """Advance one clock. The input sign is ignored by this magnitude unit."""
        if last and not valid:
            raise ValueError("ACC last requires a valid input beat")
        planned = None
        if valid:
            if self._closed:
                raise ValueError("ACC row already closed")
            data = require_word(data)
            exponent = (data >> 11) & 63
            if exponent == 63:
                raise ValueError("ACC cannot accept the reserved exponent")
            n = self._count + 1
            if n > _MAX_LENGTH or (n == _MAX_LENGTH and not last):
                raise ValueError("ACC row exceeds 8192 terms")
            if last:
                if self._mode in (AccMode.MEAN, AccMode.SCALE_N):
                    if n & (n - 1):
                        raise ValueError("ACC MEAN and SCALE_N require a power-of-two length")
                    lg = n.bit_length() - 1
                    self._offset = -lg if self._mode == AccMode.MEAN else lg
                self._closed = True
                self._inject = bool(self._eps >> 11)
            planned = self._plan(data, exponent - 31, last and not self._inject)
            self._count = n
        elif self._inject:
            # Compensate MEAN's division so that the epsilon itself is
            # unchanged. SCALE_N multiplies both the sum and the epsilon.
            top = (self._eps >> 11) - 31 - min(self._offset, 0)
            planned = self._plan(self._eps, top, True)
            self._inject = False

        # Planning reads the pre-edge sum. Only now can the delayed term
        # become visible to the next invocation of _plan.
        output = self._normalize() if self._normalizing else None
        if output is not None:
            self._result = output
        self._normalizing = False
        if self._aligned is not None:
            term = self._aligned
            self._sum = (self._sum >> term.rebase) + term.aligned
            self._sum_anchor = term.anchor
            self._normalizing = term.last
        self._aligned, self._term = self._term, planned
        return output

    def finish(self) -> int:
        """Drain an already closed row and return its raw E6M11 result."""
        if not self._closed:
            raise ValueError("ACC requires a final valid beat")
        while self._result is None:
            self.step(valid=False)
        return self._result


def acc_row_checked(
    words: Sequence[int], mode: AccMode, *, bubbles: Sequence[int] | None = None,
    eps: int = _DEFAULT_EPS, guard_w: int = 6,
) -> tuple[int, bool]:
    """Return the word and output_error. bubbles[i] counts idle clocks before term i."""
    n = len(words)
    if not 1 <= n <= _MAX_LENGTH:
        raise ValueError("ACC expects 1..8192 terms")
    if bubbles is not None and len(bubbles) != n:
        raise ValueError("ACC expects a bubble count for each term")
    acc = Accumulator(mode, eps=eps, guard_w=guard_w)
    for i, word in enumerate(words):
        if bubbles is not None:
            gap = bubbles[i]
            if type(gap) is not int or gap < 0:
                raise ValueError("ACC bubble counts must be nonnegative integers")
            # Once both feedback slots are empty, further bubbles are inert.
            for _ in range(min(gap, 2)):
                acc.step(valid=False)
        acc.step(valid=True, data=word, last=i == n - 1)
    return acc.finish(), acc.error


def acc_row(
    words: Sequence[int], mode: AccMode, *, bubbles: Sequence[int] | None = None,
    eps: int = _DEFAULT_EPS, guard_w: int = 6,
) -> int:
    """Reduce one row. Without a bubble sequence, inputs arrive every clock."""
    return acc_row_checked(words, mode, bubbles=bubbles, eps=eps, guard_w=guard_w)[0]


def row_factor(
    words: Sequence[int], mode: AccMode, *, bubbles: Sequence[int] | None = None,
    eps: int = _DEFAULT_EPS, guard_w: int = 6,
) -> int:
    """Apply the VPU's RR selection to a row of already rounded ACC terms."""
    total = acc_row(words, mode, bubbles=bubbles, eps=eps, guard_w=guard_w)
    return reciprocal(total) if mode == AccMode.SUM else rsqrt(total)
