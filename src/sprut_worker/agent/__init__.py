"""Node agent: the only caller of the node-scoped RPCs of NodeRegistryService.

Modules (sprut-contracts docs/node-registry.md):

- contract: limits, bounds, reason codes, states and RPC policies of the contract;
- canonical_json: canonical JSON and object_hash;
- identity: node_id from the certificate's URI SAN, boot_id from the kernel;
- commands: ProfileTask bounds and digest, durable request_id dedup (CommandLedger, CommandGate);
- rpc: mTLS channel and RegistryClient (deadlines, retries, reason codes of rejections);
- agent: the lifecycle (Agent) and its ports (Registry, PreflightEvaluator, ProfileTaskHandler);
- supervisor: supervised child processes (deadline, output cap, process-group kill, reaping);
- profiling: statistics, the supervised benchmark and its TaskProfile (SupervisedProfileHandler);
- workloads, devices: which tasks and devices this worker measures (sections 7, 9);
- freshness: profile keys and invalidation (section 8);
- worker, preflight: the worker probe, capabilities and the agent preflight checks;
- config, app: the JSON configuration and the ``sprut-worker agent`` wiring.
"""
