"""The pre-approved benchmark workloads of the image (S1 work item 5: an MLP forward/backward).

A ProfileTask names its workload by hashes only: task_hash, model_hash and
data_hash are the object_hash (docs/canonical-json.md) of the documents
below, computed by the agent (sprut_worker.agent.workloads). A task whose
hashes are not those of a workload of this image is refused before
measuring (docs/node-registry.md 7, REJECTED). Nothing is downloaded and no
model weights are shipped: the fixture builds its parameters and data from
seeds.

S1 fixture: the CPU workload is a small MLP in pure Python (defined before
torch was in the image, and kept torch-free so a CPU benchmark child stays
small under RLIMIT_AS); it computes in IEEE double precision, hence dtype
"float64". The real training workloads (S3, with torch) replace it (their
hashes differ, so profiles of the fixture are never reused for them).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class MlpWorkload:
    name: str
    # Layer widths: input, hidden..., output; tanh between layers, MSE loss, plain SGD.
    layers: tuple[int, ...]
    init_seed: int
    data_seed: int
    # Learning rate in millionths (canonical JSON has no floats).
    learning_rate_ppm: int
    dtype: str

    @property
    def learning_rate(self) -> float:
        return self.learning_rate_ppm / 1_000_000

    def task_document(self) -> dict[str, object]:
        return {
            "kind": "benchmark_task",
            "name": self.name,
            "workload": "mlp",
            "activation": "tanh",
            "loss": "mse",
            "optimizer": "sgd",
            "learning_rate_ppm": self.learning_rate_ppm,
        }

    def model_document(self) -> dict[str, object]:
        return {
            "kind": "benchmark_model",
            "name": self.name,
            "layers": list(self.layers),
            "init": "uniform_fan_in",
            "init_seed": self.init_seed,
        }

    def data_document(self) -> dict[str, object]:
        return {
            "kind": "benchmark_data",
            "name": self.name,
            "generator": "uniform_unit",
            "features": self.layers[0],
            "targets": self.layers[-1],
            "data_seed": self.data_seed,
        }


MLP_FIXTURE: Final = MlpWorkload(
    name="mlp-fixture-v1",
    layers=(8, 16, 4),
    init_seed=1,
    data_seed=2,
    learning_rate_ppm=10_000,
    dtype="float64",
)

WORKLOADS: Final[dict[str, MlpWorkload]] = {MLP_FIXTURE.name: MLP_FIXTURE}
