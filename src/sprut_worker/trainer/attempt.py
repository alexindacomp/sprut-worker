"""One rank of one attempt: rendezvous, first messages, Gloo, smoke (docs/collectives.md 5.3, 6).

Order on every rank:

1. build the local tensors (the plan's; a test fault may change them) and
   hash them; a local hash other than the plan's is TENSOR_SCHEMA_MISMATCH;
2. TCPStore (rank 0 hosts it, bound exactly), PrefixStore ``sprut/{attempt_id}``;
3. write the first message (with the hash of the tensors actually built, also
   when it differs from the plan, so every peer sees the difference instead of
   a missing key), read every rank's first message until store_connect_ms and
   compare them (hello_verdict); on any difference no tensor collective runs
   and the rank fails with failed_seq 0. Rank 0 keeps the store up until every
   rank has read (or the deadline), so all ranks reach the same verdict;
4. the CPU Gloo process group on the same PrefixStore; every socket the
   trainer listens on is bound to the plan's gloo (or, on rank 0, tcpstore)
   bind address (else TRAINER_FAILED); then ``joined``;
5. the smoke sequence (smoke.SmokeRunner).
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from typing import Protocol

from torch._C._distributed_c10d import PrefixStore, TCPStore

from sprut_worker.trainer import collective as coll
from sprut_worker.trainer.checks import Abort, hello_verdict, trainer_hello
from sprut_worker.trainer.collective import TrainerFailure
from sprut_worker.trainer.contract import ReasonCode
from sprut_worker.trainer.protocol import SmokeResult, TrainerPlan, TrainerSpec
from sprut_worker.trainer.schema import SchemaError, TensorLayout, tensor_layout
from sprut_worker.trainer.smoke import SmokeRunner


class Guard(Protocol):
    """Deadlines of the phases and collectives (child.OpGuard)."""

    def phase(self, seq: int, limit_ms: int, reason: ReasonCode) -> None: ...

    def clear(self) -> None: ...

    def begin(self, seq: int) -> None: ...

    def done(self, seq: int) -> None: ...


class Attempt:
    def __init__(
        self,
        spec: TrainerSpec,
        plan: TrainerPlan,
        guard: Guard,
        on_joined: Callable[[], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._spec = spec
        self._plan = plan
        self._guard = guard
        self._on_joined = on_joined
        self._clock = clock
        self._store: TCPStore | None = None
        self._gloo = coll.GlooCollective()

    def _local_layout(self) -> TensorLayout:
        fault = self._spec.fault
        tensors = fault.tensors if fault is not None and fault.tensors is not None else None
        try:
            return tensor_layout(self._plan.tensors if tensors is None else tensors)
        except SchemaError as exc:
            raise TrainerFailure(ReasonCode.TENSOR_SCHEMA_MISMATCH, 0, str(exc)) from None

    def run(self) -> SmokeResult:
        spec, plan = self._spec, self._plan
        timeouts = plan.timeouts
        os.environ["GLOO_SOCKET_IFNAME"] = spec.gloo_interface
        layout = self._local_layout()

        self._guard.phase(0, timeouts.store_connect_ms, ReasonCode.RENDEZVOUS_TIMEOUT)
        deadline = self._clock() + timeouts.store_connect_ms / 1000
        self._store = coll.open_store(
            spec.rank,
            plan.rendezvous_ip,
            plan.rendezvous_port,
            spec.tcpstore_bind_ip,
            timeouts.store_connect_ms,
        )
        store = PrefixStore(coll.store_prefix(plan.attempt_id), self._store)
        hello = trainer_hello(
            plan.run_id, plan.attempt_id, plan.plan_digest, layout.tensor_schema_hash
        )
        hellos = coll.exchange_hellos(store, spec.rank, plan.world_size, hello, deadline)
        abort = hello_verdict(hellos).abort
        if abort is None and layout.tensor_schema_hash != plan.tensor_schema_hash:
            abort = Abort(ReasonCode.TENSOR_SCHEMA_MISMATCH, spec.rank, "local tensor schema")
        if abort is not None:
            if spec.rank == 0:
                coll.linger_until_read(store, plan.world_size, deadline)
            raise TrainerFailure(
                abort.reason_code, 0, f"first message: rank {abort.rank} field {abort.field}"
            )
        self._guard.clear()

        self._guard.phase(0, timeouts.process_group_init_ms, ReasonCode.RENDEZVOUS_TIMEOUT)
        coll.init_process_group(
            store,
            spec.rank,
            plan.world_size,
            max(timeouts.process_group_init_ms, timeouts.collective_ms),
        )
        self._guard.clear()
        allowed = {spec.gloo_bind_ip}
        if spec.rank == 0:
            allowed.add(spec.tcpstore_bind_ip)
        coll.check_listeners(allowed)
        self._on_joined()

        fault = spec.fault
        runner = SmokeRunner(
            self._gloo,
            self._guard,
            spec.rank,
            plan.world_size,
            layout,
            plan.smoke,
            spec.gloo_interface,
            fault=None if fault is None else fault.status_at,
        )
        return runner.run()

    def close(self) -> None:
        with contextlib.suppress(RuntimeError):
            self._gloo.close()
        self._store = None
