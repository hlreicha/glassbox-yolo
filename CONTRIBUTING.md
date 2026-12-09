# Contributing to Glassbox YOLO

Use Python 3.13 for development; retain compatibility with Python 3.10–3.13 unless the project explicitly changes its supported versions. Install [uv](https://docs.astral.sh/uv/) and clone the repository (or your fork), and work from the repository root. These instructions are for developing Glassbox YOLO itself, not installing it in a consumer application. See [Installation](README.md#installation) for package usage.

```bash
git clone https://github.com/hlreicha/glassbox-yolo.git
cd glassbox-yolo
uv python install 3.13
uv lock --check
uv sync --locked --extra export --group integration
uv run pre-commit install
uv run ruff check --fix .
uv run ruff format .
uv run pre-commit run --all-files
uv run pytest -q
uv build
uvx twine check dist/*
```

The committed lockfile describes the default PyPI environment. For CPU-only development, use a separate environment with the PyTorch CPU backend:

```bash
uv venv --python 3.13
uv pip install --torch-backend cpu --group dev --group integration -e '.[export]'
uv run --no-sync pytest --cov=glassbox_yolo --cov-report=term-missing
```

On macOS, omit `--torch-backend cpu` and use native PyPI wheels. For CUDA, select a compatible PyTorch backend for your drivers (see the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)). CPU/CUDA-specific installations do not consume the default lock resolution; use `--no-sync` for subsequent commands in those environments.

The repository contains example training configurations in `train_configs/`; copy and edit one if you need a local training fixture. The user-facing README provides a self-contained configuration for installed-package users.

## Code standards

Use modern annotations supported by Python 3.10, Google-style public docstrings, standard library logging, Pydantic for validated boundaries, and frozen slotted dataclasses for immutable metadata. Keep CLI functions thin and numerical kernels separately testable. Avoid new dependencies unless necessary. Prefer explicit exceptions to silently continuing after failed model loading or resume requests.

The existing Ruff baseline is a required check. Broader lint rules and full static typing are incremental goals. Diagnostic commands:

```bash
uv pip install ty deptry
uv run --no-sync ty check src/glassbox_yolo
uv run --no-sync deptry src
uv export --locked --no-dev --all-extras --no-emit-project --no-hashes -o /tmp/glassbox-dependencies.txt
uvx pip-audit --no-deps --disable-pip -r /tmp/glassbox-dependencies.txt
```

Type and dependency diagnostics are advisory until legacy violations are resolved. Do not blanket-ignore diagnostics merely to obtain a green build. Run real release and ONNX tests before changing checkpoint reconstruction or numerical kernels:

```bash
GLASSBOX_YOLO_TEST_RELEASE=1 OMP_NUM_THREADS=1 uv run --no-sync pytest -v tests/test_weights.py tests/test_onnx_parity.py
```

Test new features with small local fixtures; network and GPU tests must not be necessary for the default suite. The distribution workflow checks installation and inference from a built wheel in an isolated directory. It builds artifacts only, and does not publish to PyPI.

Update `CHANGELOG.md` for user-visible changes; keep migration and PR review notes out of the README. Include reproduction steps and test evidence in pull requests. Avoid committing datasets, weights, build products or credentials.
