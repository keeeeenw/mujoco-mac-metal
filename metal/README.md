# Metal Backend Documentation Hub

Welcome to the technical documentation for **MuJoCo Mac Metal** (`mujoco_metal`). For a high-level overview, quick start, performance snapshot, and visual demo showcase, start with the [main repository README](../README.md).

## Technical Guides & References

- **[Coverage Matrix (`COVERAGE.md`)](COVERAGE.md):** Reconciled feature-by-feature and binding-by-binding support contract against MuJoCo `3.10.0`.
- **[Milestone Status (`STATUS.md`)](STATUS.md):** Detailed engineering summary for all 16 completed milestones (`005`–`020`) and historical test evidence.
- **[Install & Diagnostics (`INSTALL.md`)](INSTALL.md):** Source setup, local wheel builds (`64` bundled Metal shaders), PyPI notes, `doctor --gpu`, and `mjpython` viewer setup.
- **[Architecture & Profiles (`DEVELOPMENT.md`)](DEVELOPMENT.md):** Execution profiles (`integrated_scalable_v1`, `integrated_euler_v1`, etc.), pipeline stages, solver behavior, and fixture tolerances.
- **[API & State Contracts (`API.md`)](API.md):** `MetalSimulation`, stage/query/inverse APIs, persistent MPS device buffers, residual precision planes, selective resets, and checkpoint snapshots.
- **[Qualification Record (`QUALIFICATION.md`)](QUALIFICATION.md):** Reproducibility manifests, CPU-vs-Metal parity gates, and hardware/environment scope.
- **[Runnable Demo Gallery (`examples/demo_gallery.md`)](examples/demo_gallery.md):** Index of all 33 native Metal demos, physics capabilities, and launch commands.
- **[Benchmarks (`benchmarks/README.md`)](benchmarks/README.md):** M1 Max throughput measurements, CPU comparison methodology, and reproduction scripts.
- **[Apple Silicon FAQ (`FAQ.md`)](FAQ.md):** Metal physics vs. OpenGL rendering, PyTorch MPS vs. JAX/MLX, and troubleshooting tips.
- **[License (`LICENSE`)](LICENSE) & [Attribution (`NOTICE`)](NOTICE).**
