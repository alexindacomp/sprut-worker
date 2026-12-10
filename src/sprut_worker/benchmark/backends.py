"""Compute backends of the benchmark: the port and its CPU and CUDA implementations.

``measure`` drives a backend through microbatch forward/backward passes,
the device <-> CPU buffer copies of a local step and optimizer steps; every
blocking measurement point calls ``synchronize`` first, so a backend that
only enqueues work (CUDA) is timed to completion, not to the enqueue.

- PurePythonMlp: the S1 CPU backend (standard library only). It trains the
  MLP fixture for real (forward, backward, SGD step), slowly; it is the
  workload the CPU profile of the fixture measures.
- TorchCudaMlp: the same MLP on a CUDA device with torch. The image carries the
  CPU-only torch, so it raises BackendUnavailable here (no CUDA device); the
  real CUDA run is a hardware check for later (T15, 08-STAGE-1-DISCOVERY).
"""

from __future__ import annotations

import importlib
import math
import random
from typing import Any, Protocol

from sprut_worker.benchmark.protocol import DeviceKind
from sprut_worker.benchmark.workloads import MlpWorkload

# Examples generated once per backend and reused cyclically (data is not timed).
DATA_POOL: int = 64


class BackendUnavailable(Exception):
    """The backend cannot run here (e.g. no torch, no CUDA); the text is a diagnostic."""


class ComputeBackend(Protocol):
    def compute(self, examples: int) -> None:
        """Forward and backward of one microbatch; gradients accumulate."""

    def copy(self) -> None:
        """The device <-> CPU buffer copies of one local step (gradients out and back)."""

    def step(self) -> None:
        """One optimizer step; clears the accumulated gradients."""

    def synchronize(self) -> None:
        """Waits until every enqueued operation has finished."""

    def peak_vram_bytes(self) -> int: ...


class PurePythonMlp:
    """The MLP fixture in pure Python on the CPU (float64, tanh hidden layers, MSE, SGD)."""

    def __init__(self, workload: MlpWorkload) -> None:
        init = random.Random(workload.init_seed)  # noqa: S311 - a fixture, not cryptography
        self._lr = workload.learning_rate
        self._weights: list[list[list[float]]] = []
        self._biases: list[list[float]] = []
        for fan_in, fan_out in zip(workload.layers, workload.layers[1:], strict=False):
            bound = 1 / math.sqrt(fan_in)
            self._weights.append(
                [[init.uniform(-bound, bound) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self._biases.append([init.uniform(-bound, bound) for _ in range(fan_out)])
        self._grad_w = [[[0.0] * len(row) for row in w] for w in self._weights]
        self._grad_b = [[0.0] * len(b) for b in self._biases]
        data = random.Random(workload.data_seed)  # noqa: S311 - a fixture
        features, targets = workload.layers[0], workload.layers[-1]
        self._data = [
            ([data.random() for _ in range(features)], [data.random() for _ in range(targets)])
            for _ in range(DATA_POOL)
        ]
        self._cursor = 0
        self._buffer = [0.0] * sum(len(row) for w in self._weights for row in w)

    def compute(self, examples: int) -> None:
        for _ in range(examples):
            x, y = self._data[self._cursor]
            self._cursor = (self._cursor + 1) % DATA_POOL
            self._train_example(x, y)

    def _train_example(self, x: list[float], y: list[float]) -> None:
        activations = [x]
        last = len(self._weights) - 1
        for index, (weights, biases) in enumerate(zip(self._weights, self._biases, strict=True)):
            inputs = activations[-1]
            z = [
                sum(w * a for w, a in zip(row, inputs, strict=True)) + b
                for row, b in zip(weights, biases, strict=True)
            ]
            activations.append(z if index == last else [math.tanh(v) for v in z])
        delta = [o - t for o, t in zip(activations[-1], y, strict=True)]
        for index in range(last, -1, -1):
            inputs = activations[index]
            grad_w, grad_b = self._grad_w[index], self._grad_b[index]
            for row, d in enumerate(delta):
                grad_b[row] += d
                grad_row = grad_w[row]
                for col, a in enumerate(inputs):
                    grad_row[col] += d * a
            if index:
                weights = self._weights[index]
                delta = [
                    sum(weights[row][col] * d for row, d in enumerate(delta)) * (1 - a * a)
                    for col, a in enumerate(inputs)
                ]

    def copy(self) -> None:
        position = 0
        for grad in self._grad_w:
            for row in grad:
                self._buffer[position : position + len(row)] = row
                row[:] = self._buffer[position : position + len(row)]
                position += len(row)

    def step(self) -> None:
        lr = self._lr
        for weights, grads in zip(self._weights, self._grad_w, strict=True):
            for weight_row, grad_row in zip(weights, grads, strict=True):
                for col, g in enumerate(grad_row):
                    weight_row[col] -= lr * g
                    grad_row[col] = 0.0
        for biases, grads_b in zip(self._biases, self._grad_b, strict=True):
            for unit, g in enumerate(grads_b):
                biases[unit] -= lr * g
                grads_b[unit] = 0.0

    def synchronize(self) -> None:
        return None

    def peak_vram_bytes(self) -> int:
        return 0

    def state(self) -> tuple[list[list[list[float]]], list[list[float]]]:
        """A copy of the parameters (weights, biases), for checks."""
        return [[row[:] for row in w] for w in self._weights], [b[:] for b in self._biases]


class TorchCudaMlp:
    """The MLP fixture on one CUDA device with torch (not exercised: CPU-only torch)."""

    def __init__(self, workload: MlpWorkload, device_id: str) -> None:
        try:
            torch: Any = importlib.import_module("torch")
        except ImportError:
            raise BackendUnavailable("torch is not installed in the worker") from None
        if not torch.cuda.is_available():
            raise BackendUnavailable("torch sees no CUDA device")
        if workload.dtype != "float64":
            raise BackendUnavailable(f"dtype {workload.dtype} is not supported")
        self._torch = torch
        self._device = torch.device(device_id)
        dtype = torch.float64
        torch.manual_seed(workload.init_seed)
        layers: list[Any] = []
        for index, (fan_in, fan_out) in enumerate(
            zip(workload.layers, workload.layers[1:], strict=False)
        ):
            layers.append(torch.nn.Linear(fan_in, fan_out, dtype=dtype))
            if index < len(workload.layers) - 2:
                layers.append(torch.nn.Tanh())
        self._model = torch.nn.Sequential(*layers).to(self._device)
        self._params = list(self._model.parameters())
        for param in self._params:
            param.grad = torch.zeros_like(param)
        self._optimizer = torch.optim.SGD(self._params, lr=workload.learning_rate)
        data = torch.Generator().manual_seed(workload.data_seed)
        shape_x, shape_y = (DATA_POOL, workload.layers[0]), (DATA_POOL, workload.layers[-1])
        self._x = torch.rand(shape_x, generator=data, dtype=dtype).to(self._device)
        self._y = torch.rand(shape_y, generator=data, dtype=dtype).to(self._device)
        self._buffers = [torch.empty(p.shape, dtype=dtype, device="cpu") for p in self._params]
        torch.cuda.reset_peak_memory_stats(self._device)

    def compute(self, examples: int) -> None:
        out = self._model(self._x[:examples])
        loss = ((out - self._y[:examples]) ** 2).sum() * 0.5
        loss.backward()

    def copy(self) -> None:
        for param, buffer in zip(self._params, self._buffers, strict=True):
            buffer.copy_(param.grad)
            param.grad.copy_(buffer)

    def step(self) -> None:
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=False)

    def synchronize(self) -> None:
        self._torch.cuda.synchronize(self._device)

    def peak_vram_bytes(self) -> int:
        return int(self._torch.cuda.max_memory_allocated(self._device))


def open_backend(workload: MlpWorkload, device_type: DeviceKind, device_id: str) -> ComputeBackend:
    if device_type == DeviceKind.CUDA:
        return TorchCudaMlp(workload, device_id)
    if workload.dtype != "float64":
        raise BackendUnavailable(f"dtype {workload.dtype} is not supported on the CPU backend")
    return PurePythonMlp(workload)
