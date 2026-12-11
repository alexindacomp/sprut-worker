"""mTLS identity at start-up (docs/node-registry.md 2): a bad node certificate never connects.

The agent reads its node_id only from the mounted node certificate (exactly one
URI SAN urn:sprut:node:<lowercase UUID>) and checks the key against it before
any RPC. A certificate without a node identity or a key of another
certificate stops the agent with IdentityError (exit code 1 of
``sprut-worker agent``) and not one TCP connection reaches the coordinator
address; there is no insecure or identity-less fallback. Wrong CA and wrong
server name on a live mTLS server are in test_rpc.py.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

from sprut_worker.agent import app
from sprut_worker.agent.app import run_agent
from sprut_worker.agent.config import parse_config
from sprut_worker.agent.identity import IdentityError
from tests.agent.pki import NODE_ID, Issued, TestCa
from tests.agent.test_app import BOOT_ID, PROBE, NoPreflight, NoProfiles, _document

OTHER_NODE_ID = "4f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"


type Pair = tuple[bytes, bytes]  # certificate PEM, private key PEM


def _pair(issued: Issued) -> Pair:
    return issued.certificate_pem, issued.key_pem


def _client(*uris: str) -> Callable[[TestCa], Pair]:
    """A client-auth certificate of the cluster CA with exactly these URI SANs, and its key."""
    return lambda ca: _pair(
        ca.issue(
            sans=[x509.UniformResourceIdentifier(u) for u in uris],
            usage=ExtendedKeyUsageOID.CLIENT_AUTH,
        )
    )


def _with_other_key(ca: TestCa) -> Pair:
    return ca.node().certificate_pem, ca.node().key_pem


PAIRS = [
    pytest.param(lambda ca: _pair(ca.server()), id="coordinator-certificate-without-node-uri"),
    pytest.param(_client(f"spiffe://sprut/node/{NODE_ID}"), id="uri-san-of-another-scheme"),
    pytest.param(_client(f"urn:sprut:node:{NODE_ID.upper()}"), id="node-uri-not-lowercase"),
    pytest.param(
        _client(f"urn:sprut:node:{NODE_ID}", f"urn:sprut:node:{OTHER_NODE_ID}"),
        id="two-node-uris",
    ),
    pytest.param(_with_other_key, id="key-of-another-certificate"),
]


def _write(tmp: Path, ca: TestCa, pair: Pair) -> None:
    (tmp / "ca.pem").write_bytes(ca.pem)
    (tmp / "node.pem").write_bytes(pair[0])
    (tmp / "node.key").write_bytes(pair[1])
    (tmp / "state").mkdir()


@pytest.mark.parametrize("make", PAIRS)
def test_bad_node_identity_stops_the_agent_before_any_connection(
    tmp_path: Path, make: Callable[[TestCa], Pair]
) -> None:
    ca = TestCa()
    _write(tmp_path, ca, make(ca))
    connections: list[object] = []
    canary: list[object] = []

    async def main() -> BaseException | None:
        accepted = asyncio.Event()

        async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            connections.append(writer.get_extra_info("peername"))
            accepted.set()
            writer.close()

        listener = await asyncio.start_server(accept, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        config = parse_config(_document(tmp_path, f"127.0.0.1:{port}"))
        refusal: BaseException | None = None
        try:
            await run_agent(
                config,
                preflight=NoPreflight(),
                handler=NoProfiles(),
                probe=PROBE,
                boot_id=BOOT_ID,
                stop=asyncio.Event(),
            )
        except IdentityError as exc:
            refusal = exc
        try:
            # #4 QR-3: a canary connection after the refusal. The listener accepts in
            # arrival order, so once the canary is recorded every earlier connection
            # (one the agent might have opened) has been recorded as well.
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            canary.append(writer.get_extra_info("sockname"))
            await asyncio.wait_for(accepted.wait(), 10)
            while canary[0] not in connections:
                accepted.clear()
                await asyncio.wait_for(accepted.wait(), 10)
            writer.close()
        finally:
            listener.close()
            await listener.wait_closed()
        return refusal

    refusal = asyncio.run(main())

    assert isinstance(refusal, IdentityError)
    assert connections == canary  # the canary only: the agent never connected
    # Nothing was recorded either.
    assert list((tmp_path / "state").iterdir()) == []


@pytest.mark.parametrize("make", PAIRS)
def test_bad_node_identity_is_exit_code_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[TestCa], Pair],
) -> None:
    # Keep the test process's logging as it is (main configures JSON logging on stderr).
    monkeypatch.setattr(app, "configure_logging", lambda: None)
    ca = TestCa()
    _write(tmp_path, ca, make(ca))
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(_document(tmp_path)), encoding="utf-8")

    assert app.main(path) == 1
