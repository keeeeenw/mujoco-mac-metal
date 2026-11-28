# SDF screw chute (signed-distance contact)

Use the [shared source setup](../INSTALL.md#development-source), with its Python
environment active, and run these commands from the repository root.
This integrated demo requires current main source; it is not supported by the
published 0.4.0 wheel alone.

A static signed-distance chute (procedural helical tube mesh with authored
vertex lists) guides three spheres from pre-placed bore positions to the
floor. Ball/chute and floor contacts exercise the native Halton-seeded
gradient-descent SDF narrow phase against mesh-octree SDFs, with a live
contact-count and penetration overlay in the caption band. One ball threads
the helix eye (testing no-spurious-contact); the others ride the walls.
Rest equilibria with friction are non-unique, so the check gates
traverse/exit, impact-transient and settle envelopes plus early parity, not
exact spots. Rendering uses MuJoCo OpenGL; playback speed is presentation
only, not a physics throughput claim.

Run a CPU reference smoke test:

```bash
PYTHONPATH=metal python metal/examples/sdf_chute.py --mode cpu --headless --check --steps 900
```

Run the native Metal comparison check on an Apple Silicon Mac:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=metal:metal/examples python metal/examples/sdf_chute.py --headless --check --steps 900
```

Record the side-by-side native Metal and CPU MuJoCo renders (left panel native,
right CPU):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=metal:metal/examples python metal/examples/sdf_chute.py --record metal/examples/assets/sdf_chute.gif --steps 900
```

![SDF screw chute](assets/sdf_chute.gif)

The `--headless --check` run asserts actual native behavior: all three balls
exit the tube and settle on the floor, SDF contacts engage through the
traverse, penetration stays within the compliant impact bound, and
native/CPU positions agree across the full 900-step rollout (`6.49e-8 m`
maximum position difference, `8.08e-8` maximum quaternion difference,
`24.740 mm` maximum compliant penetration against the `35 mm` bound, and
`18.403 N` peak native SDF contact force). Loaded 20-step checkpoint replays
and a bounded native Mac viewer (`109` rendered native steps; `1x playback` in
the 45-frame / `1.8 s` recorded GIF denotes presentation frame cadence rather
than interactive wall-clock rate) pass at the same runtime seal. Supplemental
formed-Hessian stationarity diagnostics exceed `2e-6` at four impact steps
(`506, 507, 514, 515`) while every step satisfies the configured `1e-5` solver
stopping tolerance within `5` iterations. Cargo-cargo pairs are excluded
(staggered starts, budget), and the thin tube walls are an open mesh with
documented rim sign behavior. Milestone 013 qualifies plugin-free compiled
octrees, the five pinned bundled SDF providers, all eight rigid collision
partners (including Plane-SDF and Mesh-SDF), and pair/geom margin and gap;
heightfield-SDF remains unsupported in pinned MuJoCo 3.10.0 (zero contacts with
warning), and third-party SDF plugins and flex-SDF retain later milestones.

Lighting and the dark checkerboard match the robotic marble music machine.
