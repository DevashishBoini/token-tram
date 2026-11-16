# token-tram
Mini inference engine (learning project)

Model: `Qwen/Qwen3-0.6B`

## Setup

Uses [Poetry](https://python-poetry.org/). Install it once (`pipx install poetry`), then from the repo root:

```bash
poetry install             # creates the venv and installs runtime + dev deps from poetry.lock
```

Run commands inside the venv with `poetry run`, e.g. `poetry run pytest tests/`.

## Model

Download once into `models/` (git-ignored):

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

## Reference outputs

Run from the repo root:

```bash
poetry run python reference/make_golden.py   # writes reference/golden.json
```

## Tests

```bash
poetry run pytest tests/
```

## Progress

- [ ] Chapter 3: forward pass and generation
