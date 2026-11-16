# token-tram
Mini inference engine (learning project)

Model: `Qwen/Qwen3-0.6B`

## Setup

```bash
pip install -e ".[dev]"
```

## Reference outputs

```bash
python reference/make_golden.py   # writes reference/golden.json
```

## Tests

```bash
pytest tests/
```

## Progress

- [ ] Chapter 3: forward pass and generation
