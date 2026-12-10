"""The benchmark child process: timed iterations of one ProfileTask on one device.

The node agent's supervisor (sprut_worker.agent.supervisor) starts it as
``python -m sprut_worker.benchmark run`` with the spec on stdin and reads one
bounded JSON result from stdout (protocol). ``probe`` reports the devices and
the CPU Gloo check of the worker once at agent start. A ``run`` on the CPU uses
the standard library only (it never imports torch), so a child stays small
under its memory limit; ``probe`` and the CUDA backend import torch.

Modules:

- protocol: the spec, result and probe formats and their bounds (both sides);
- workloads: the pre-approved benchmark workloads (S1: an MLP fixture);
- backends: the compute backend port, the pure-Python CPU backend and the
  CUDA backend (needs a CUDA build of torch; the image has the CPU-only one);
- measure: warmup and measured iterations into raw timing series;
- fake: the fake backend, clock and faults for tests (never chosen by a command);
- gpu_timing: CUDA events vs synchronized wall clock (T15);
- probe: device and Gloo probing;
- child: the process entry point (``__main__``).
"""
