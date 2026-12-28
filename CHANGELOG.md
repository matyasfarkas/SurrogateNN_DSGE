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
- Preserve the failed and passing eight-chain comparisons. No conclusion
  about the longer sweep or nonlinear HLT estimation is included.
