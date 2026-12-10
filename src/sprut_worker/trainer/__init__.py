"""The trainer child: one rank of one collective-smoke attempt (stage S2).

The node agent starts ``python -m sprut_worker.trainer run`` once per PC and
attempt, in its own process group, with the TrainerSpec on stdin, and reads
JSON-line events from stdout (protocol). Rules: sprut-contracts
docs/collectives.md sections 5-8.

Modules:

- contract: the numbers and names of registry/collectives.json it uses;
- schema: tensor schema rules, flatten offsets, tensor_schema_hash (no torch);
- protocol: the spec, the AttemptPlan checks the trainer relies on, events,
  SmokeResult and its bounds (no torch);
- checks: first-message, status-table, sequence, latency and smoke-result
  verdicts (no torch);
- host: interface counters, RSS, parent-death signal;
- collective: TCPStore (exact bind via master_listen_fd), PrefixStore,
  first-message exchange, CPU Gloo process group, error classification;
- smoke: the collective-smoke sequence and its measurements;
- attempt: the phases of one rank;
- child: the process entry point, event writer and deadline guard.
"""
