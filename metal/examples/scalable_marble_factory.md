# Scalable marble feed

This fixture runs fifteen isolated marble lanes in one model. Each rolling
marble stays in its own three-sided chute; lane-specific collision groups
exclude cross-lane pairs while retaining every physically possible floor and
rail contact. The 1 mm contact margin supplies stable contact rows at exact
geometric tangency, with no initial penetration.

The compiled model has 90 DOFs, 45 broad-phase pairs, 45 contact slots, and 390
allocated constraint rows. A 30-step pinned CPU and native Metal run reaches 45
active pairs, 45 contacts, and 270 active rows. These counts clear the former
64-DOF, 16-pair, 24-slot, and 256-row limits without the quadratic candidate and
row growth of an all-to-all marble pile. The current conservative block-sparse
workspace estimate is 2,942,109 bytes, within the demo's explicit 1 GiB limit.

![Scalable marble feed](assets/scalable_marble_factory.gif)

Run the CPU oracle and native Metal qualification checks with:

```sh
./run --cpu python metal/examples/scalable_marble_factory.py --steps 30 --mode cpu --check
./run python metal/examples/scalable_marble_factory.py --steps 30 --mode metal --check --restore-check --record metal/examples/assets/scalable_marble_factory.gif
```

`--mode metal --check --restore-check` qualifies native broad-phase/contact/active-row
peaks (`45` pairs, `45` slots, `270` active rows), tracks the CPU trajectory to
`< 1e-6` `qpos` error, and verifies bitwise-exact mid-episode checkpoint replay.
