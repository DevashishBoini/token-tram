# token-tram
Mini inference engine (learning project)

Model: `Qwen/Qwen3-0.6B`

## Setup

```bash
pip install -e ".[dev]"
```

## Model

Download once into `models/` (git-ignored):

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

## Reference outputs

Run from the repo root:

```bash
python reference/make_golden.py   # writes reference/golden.json
```

## Tests

```bash
pytest tests/
```

## Progress

- [ ] Chapter 3: forward pass and generation
