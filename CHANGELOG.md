# Research snapshot: HLT first-order parity

This standalone branch contains the numerical code and selected
replication materials, not the development history or working manuscript.

- Resolve calibrated parameter dependencies before evaluating the model.
- Express HLT equilibrium conditions in productivity units and use a
  square-root Kalman filter to handle the stress cases documented in
  [the CPU audit](docs/hlt_normalized_cpu.md).
- Include Julia reference exporters, a frozen design and per-case
  comparisons for the 41 likelihood derivatives.
- Provide CPU/GPU replay, static HMC checkpoints, ordered-QZ rescoring
  and explicit convergence criteria for reporting effective samples per second.
- Preserve the failed and passing eight-chain comparisons. Report the
  [16 to 128 chain sweep](docs/hlt41_sweep.md) separately, with portable
  starting points and checks for resumed runs.
- Distinguish the [nonlinear surrogate audit](docs/hlt18_posterior.md)
  from first-order HMC throughput.
