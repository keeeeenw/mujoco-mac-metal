# Install mujoco-mac-metal

The experimental [0.4.0 release](https://pypi.org/project/mujoco-mac-metal/0.4.0/)
is available on PyPI. Use a fresh Python 3.12 environment on an Apple Silicon Mac:

```sh
python3.12 -m venv .venv-metal
source .venv-metal/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade mujoco-mac-metal
```

On macOS arm64, the default dependencies include PyTorch 2.9.1. The `metal`
extra is available when installing on another platform. The project pins
MuJoCo 3.10.0 and requires Python 3.12. Native Metal shader compilation
happens at runtime. Shader compilation may require Xcode and its separately
installed Metal Toolchain component; Command Line Tools alone may be
insufficient. The package does not build the MuJoCo core from source.

Check the environment without importing PyTorch:

```sh
mujoco-metal doctor
```

Run the optional native device smoke test with PyTorch's CPU fallback disabled:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal doctor --gpu
```

Add `--json` to either command for machine-readable diagnostics. The GPU check
uses a tiny contact-free Euler model and reports only that narrow smoke test;
it does not qualify every model or MuJoCo feature.

## Development source

The published **0.4.0** wheel contains the earlier physics profiles and their
shaders. Integrated Euler, expanded primitive collisions and condim-1/3/4/6
friction are qualified in current `main` and require a source installation.
Clone the repository for those features and the demo scripts, XML models and GIFs.
The following installs an editable checkout in an isolated environment:

```sh
git clone https://github.com/keeeeenw/mujoco-mac-metal.git
cd mujoco-mac-metal
git switch main
python3.12 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install --upgrade pip
python -m pip install -e './metal[metal,test]' pillow
export PYTORCH_ENABLE_MPS_FALLBACK=0
mujoco-metal doctor --gpu
```

For an existing checkout, fetch and update `main` before the
installation steps. Run demo commands from the repository root with this
environment active. `PYTHONPATH=metal` explicitly selects the checkout source.
Pillow is used only for recordings/plots; rendering still needs a working
MuJoCo OpenGL context. Headless physics checks do not need a viewer; offscreen
GIF recording does need OpenGL. For demos with a passive interactive viewer,
launch with `mjpython` rather than ordinary `python` on macOS.

The [gallery](examples/demo_gallery.md) links each runnable demo and its scope.
[Development coverage](DEVELOPMENT.md) is the current feature and qualification
record. Profiles reject unsupported combinations; installing this package does
not redirect arbitrary calls to `mujoco.mj_step` to Metal.

From the repository root, run CPU tests or opt into native GPU checks:

```sh
PYTHONPATH=metal python -m pytest -q metal/tests
MUJOCO_METAL_RUN_GPU=1 PYTHONPATH=metal python -m pytest -q metal/tests
```

Keep the GPU idle for qualification. Source revision `18acd8cab` passed 402
tests with GPU execution enabled. A separate environment without Torch passed
175 CPU tests, with 224 checks skipped. The final assertion/documentation update
at `6730f849e` passed 19 focused native tests with the implementation unchanged.
Optional Torch dependencies change
test collection, so the two totals are not directly additive.

## Local distribution build

Current unreleased `main` source also bundles demo
scripts, their XML models and documentation in locally built wheels. From an
installation of that development wheel, demos can be listed and run without a
repository checkout:

```sh
mujoco-metal demo --list
mujoco-metal demo humanoid_workcell --mode cpu --headless --check --steps 75
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo humanoid_workcell --mode metal --headless --check --steps 75
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo haptic_calligraphy --mode metal --headless --steps 120 --check
```

These commands are development features and are not in the published 0.4.0
wheel. The haptic check compares native dynamics and world-frame sensors against
the pinned CPU engine; it does not qualify arbitrary models. Interactive viewers
still use upstream OpenGL and must be launched through `mjpython` on macOS,
for example `mjpython -m mujoco_metal demo haptic_calligraphy --mode metal`.
Recordings require a working OpenGL context and the recording dependencies
listed by each demo.

From the repository root, build the current source version into a fresh
output directory and install that exact wheel in an isolated environment:

```sh
python -m pip install build
python -m build --outdir /tmp/mujoco-metal-dev-dist metal
python -m pip install --force-reinstall /tmp/mujoco-metal-dev-dist/mujoco_mac_metal-0.4.0-py3-none-any.whl
mujoco-metal doctor
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal doctor --gpu
```

The filename follows `metal/pyproject.toml`; update it when changing versions.
Current `main` wheels built from `./metal` bundle all 64 Metal shader resources,
pinned inventories, runtime ownership receipts and demo scripts/XML/guides, and
have been qualified in an isolated `/tmp` Python 3.12 installation with the
source checkout excluded (`doctor`, `doctor --gpu`, `coverage`, `preflight
--inventory`, `demo --list`, and native Metal `haptic_calligraphy` and
`humanoid_workcell` checks). Earlier, the published 0.4.0 PyPI wheel was
installed in a clean Python 3.12 environment on the M1 Max
and passed the GPU doctor check plus all 257 package tests with native GPU
execution enabled and MPS fallback disabled (15 shader resources in that earlier
release). Building or pushing source does not publish a PyPI release.

## PyPI release

Releases use PyPI Trusted Publishing. The publisher uses
GitHub owner `keeeeenw`, repository `mujoco-mac-metal`, workflow
`publish-metal.yml`, and GitHub Actions environment `pypi`. For a new version, update the package and module versions, qualify the
built wheel on a supported Mac, then run the repository's **Publish Metal package to PyPI** workflow manually with
`workflow_dispatch`. It builds only the distribution under `metal/` and uses
GitHub Actions OIDC; no PyPI token is needed.

### Current source qualification

Current source extends the earlier qualification with connect/weld,
mocap/state lifecycle, stateful actuators, spatial tendons and ball limits.
See [validation results](QUALIFICATION.md): 518 native GPU tests passed during
physics qualification, and 215 CPU tests passed in the final publication check.
The GPU suite was not repeated for that publication check. These features are
not included in the published 0.4.0 wheel; use the source setup above.
