"""The placeholder command line of the worker image."""

from __future__ import annotations

import io

import pytest

import sprut
from sprut_worker import __version__, cli


def test_version_prints_worker_and_contracts_versions() -> None:
    out = io.StringIO()

    assert cli.main(["version"], stdout=out) == 0

    assert out.getvalue() == (
        f"sprut-worker {__version__}\nsprut-contracts {sprut.CONTRACTS_VERSION}\n"
    )


@pytest.mark.parametrize("argv", [[], ["unknown"]])
def test_usage_error_exits_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv, stdout=io.StringIO())

    assert exc.value.code == 2


def test_generated_grpc_stubs_import() -> None:
    # The generated gRPC module checks the installed grpcio against the
    # grpcio-tools version that generated it, at import time.
    from sprut.v1 import registry_pb2_grpc

    assert hasattr(registry_pb2_grpc, "NodeRegistryServiceStub")
