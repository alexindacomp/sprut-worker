"""First-message exchange on a real in-memory store (docs/collectives.md 5.3; T25, retry).

exchange_hellos and linger_until_read run on torch's HashStore behind the
attempt's PrefixStore, exactly as the trainer uses them, with an injected
clock whose deadline has already passed (no waiting). Covered: a malformed,
oversize or deeply nested peer message is a verdict (every rank aborts the
same way before any collective), never an exception; and the keys of an
earlier attempt on the same store are invisible to a retry.
"""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from torch._C._distributed_c10d import HashStore, PrefixStore

from sprut_worker.trainer import collective as coll
from sprut_worker.trainer.checks import hello_verdict, trainer_hello
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import MAX_HELLO_BYTES

RUN = "a0000000-0000-4000-8000-000000000001"
ATTEMPT = "a1000000-0000-4000-8000-000000000001"
RETRY = "a1000000-0000-4000-8000-000000000002"
DIGEST = "d" * 64
SCHEMA = "5" * 64
# The deadline (0.0) is always in the past of this clock: no store.wait.
LATE = 1.0


def _hello(attempt_id: str = ATTEMPT) -> dict[str, str]:
    return trainer_hello(RUN, attempt_id, DIGEST, SCHEMA)


def _store(attempt_id: str, base: HashStore) -> PrefixStore:
    return PrefixStore(coll.store_prefix(attempt_id), base)


def _exchange(store: PrefixStore, rank: int, world_size: int, attempt_id: str = ATTEMPT) -> Any:
    return coll.exchange_hellos(store, rank, world_size, _hello(attempt_id), 0.0, lambda: LATE)


def _put(store: PrefixStore, rank: int, raw: bytes) -> None:
    """Writes raw bytes as a peer's first message (torch accepts bytes; its stub says str)."""
    cast(Any, store).set(coll.hello_key(rank), raw)


def _nested(depth: int) -> bytes:
    return b'{"kind":' + b"[" * depth + b"]" * depth + b"}"


def test_the_deepest_message_within_the_size_bound_fits_it() -> None:
    # Guards the cases below: the deepest nesting is right at the bound.
    assert len(_nested(507)) <= MAX_HELLO_BYTES < len(_nested(508))


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"{", id="not-json"),
        pytest.param(b"\xff\xfe{}", id="not-utf8"),
        pytest.param(b'["trainer_hello"]', id="not-an-object"),
        pytest.param(b'{"kind": 1}', id="non-string-value"),
        pytest.param(b'{"kind": "a", "kind": "b"}', id="duplicate-member"),
        pytest.param(b'{"kind": NaN}', id="nan"),
        pytest.param(
            json.dumps({**_hello(), "pad": "x" * MAX_HELLO_BYTES}).encode(), id="oversize"
        ),
        # SEC-4: the deepest nesting the size bound admits parses (no RecursionError) ...
        pytest.param(_nested(507), id="nested-at-the-bound"),
        # ... and a deeper one is refused by size before any parsing.
        pytest.param(_nested(5000), id="nested-beyond-the-bound"),
    ],
)
def test_a_malformed_peer_message_is_an_abort_of_every_rank_not_an_exception(raw: bytes) -> None:
    store = _store(ATTEMPT, HashStore())
    _put(store, 1, raw)
    for honest in (0, 2):
        store.set(coll.hello_key(honest), json.dumps(_hello()))

    verdicts = [hello_verdict(_exchange(store, rank, 3)).abort for rank in (0, 2)]

    # A malformed message compares unequal in every field: the first check decides.
    assert verdicts[0] is not None
    assert (verdicts[0].reason_code, verdicts[0].rank, verdicts[0].field) == (
        ReasonCode.STALE_ATTEMPT,
        1,
        "attempt_id",
    )
    assert verdicts[1] == verdicts[0]  # every rank reaches the same verdict


def test_a_malformed_message_of_rank_0_is_the_reference_and_still_aborts() -> None:
    store = _store(ATTEMPT, HashStore())
    _put(store, 0, b"{")

    abort = hello_verdict(_exchange(store, 1, 2)).abort

    assert abort is not None
    assert (abort.reason_code, abort.rank) == (ReasonCode.STALE_ATTEMPT, 1)


def test_every_rank_counts_itself_done_reading_so_rank_0_stops_lingering() -> None:
    store = _store(ATTEMPT, HashStore())
    for rank in range(3):
        _exchange(store, rank, 3)
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        # Bounded: a rank not counted would otherwise poll to the deadline (or forever).
        now[0] += seconds
        sleeps.append(seconds)
        assert len(sleeps) < 3, "rank 0 still lingers although every rank has read"

    coll.linger_until_read(store, 3, 10.0, clock=lambda: now[0], sleep=sleep)

    assert sleeps == []


def test_a_retry_never_reads_the_first_messages_of_the_earlier_attempt() -> None:
    base = HashStore()
    earlier = _store(ATTEMPT, base)
    for rank in range(2):
        _exchange(earlier, rank, 2)

    hellos = _exchange(_store(RETRY, base), 0, 2, RETRY)

    assert hellos[0] == _hello(RETRY)
    assert hellos[1] is None  # rank 1 of the earlier attempt is not rank 1 of the retry
    abort = hello_verdict(hellos).abort
    assert abort is not None
    assert (abort.reason_code, abort.rank) == (ReasonCode.RENDEZVOUS_TIMEOUT, 1)


def test_a_retry_does_not_count_the_readers_of_the_earlier_attempt() -> None:
    base = HashStore()
    earlier = _store(ATTEMPT, base)
    for rank in range(2):
        _exchange(earlier, rank, 2)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    coll.linger_until_read(_store(RETRY, base), 2, 1.0, clock=lambda: now[0], sleep=sleep)

    # The earlier attempt's two readers do not end the retry's linger: it waits to the deadline.
    assert now[0] >= 1.0
