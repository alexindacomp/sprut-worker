"""The benchmark child process: timed iterations of one ProfileTask on one device.

The node agent's supervisor (sprut_worker.agent.supervisor) starts it as
``python -m sprut_worker.benchmark run`` with the spec on stdin and reads one
bounded JSON result from stdout (protocol). ``probe`` reports the devices and
the CPU Gloo check of the worker once at agent start. The package uses the
standard library only, so a child stays small under its memory limit.

Modules:

- protocol: the spec, result and probe formats and their bounds (both sides);
- workloads: the pre-approved benchmark workloads (S1: an MLP fixture);
- backends: the compute backend port, the pure-Python CPU backend and the
  CUDA backend (needs torch, which is not in the image yet);
- measure: warmup and measured iterations into raw timing series;
- fake: the fake backend, clock and faults for tests (never chosen by a command);
- gpu_timing: CUDA events vs synchronized wall clock (T15);
- probe: device and Gloo probing;
- child: the process entry point (``__main__``).
"""
