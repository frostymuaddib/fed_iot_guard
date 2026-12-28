# Conversation: `decentralized` vs `--decentralized` (2026-12-28)

A record of a conversation with Claude Code about the program arguments of `src/main.py` and the matching fix in `README.md`.

---

## 1. Question

> Is the argument for running the code `python src/main.py decentralized classifier --gs --collaborative --verbose-depth=6` written as `decentralized` or `--decentralized`?

### Answer

You write it as plain **`decentralized`**, with no dashes. In `src/main.py:192` it's a positional argument:

```python
parser.add_argument('setup', help='centralized or decentralized')
```

and the value is checked as the exact string `'centralized'` or `'decentralized'` (`src/main.py:118-120`). So this command is correct:

```bash
python src/main.py decentralized classifier --gs --collaborative --verbose-depth=6
```

If you typed `--decentralized`, argparse would stop with "unrecognized arguments", because that flag doesn't exist.

Two things to know about this command:

- **`--collaborative` is already the default** (`parser.set_defaults(collaborative=True)`, `src/main.py:205`), so the command runs the same without it. With `decentralized`, collaborative mode gives you 9 setups. In each one, 8 clients have one device each and the 9th device is held out for testing. With `--no-collaborative`, each client trains alone on its own device and is tested on the other 8 (`src/main.py:120-124`).
- **No federation is used unless you add `--fedavg` or `--fedsgd`.** The default is `federated=None` (`src/main.py:212`), so each client trains its own model and the models are never combined.

---

## 2. Question

> So why does README.md say `--decentralized`? Can you check the README and fix the differences?

### Findings

I checked the README's "Program arguments" section against `src/main.py`, `src/test_hparams.py` and `src/grid_search.py`.

1. **README line 48 said `--decentralized`.** That's a typo. Everywhere else the README writes it as `decentralized`, which is what the code accepts. All the example commands were already correct.
2. **Line 48 also said** that with `--test`, collaboration "allows the use of federated learning". In the code, `--collaborative` only chooses the client setup: 8 clients with one device each, instead of each client training alone. Federation only happens if you also pass `--fedavg` or `--fedsgd` (`src/test_hparams.py:16-25`). The README also never said that `--collaborative` is the default.

Everything else checked out against the code: the example commands, the order of the arguments, `--gs`/`--test`, `--fedsgd`/`--fedavg`, and the verbose flags.

### Change made (`README.md`, line 48)

Before:

> * In case you have selected `--decentralized`, you can either let clients collaborate, using `--collaborative`, or not, using `--no-collaborative`. When running the grid search (`--gs`), collaboration allows the clients to select the hyper-parameters that give the best results on average among them (rather than all clients having its own set of best hyper-parameters. When running the final test (`--test`), collaboration allows the use of federated learning rather than having each client train its own model separately.

After:

> * In case you have selected `decentralized`, you can either let clients collaborate, using `--collaborative` (the default), or not, using `--no-collaborative`. When running the grid search (`--gs`), collaboration allows the clients to select the hyper-parameters that give the best results on average among them (rather than all clients having its own set of best hyper-parameters). When running the final test (`--test`), collaboration allows the use of federated learning rather than having each client train its own model separately; federation itself is only enabled if you also pass `--fedsgd` or `--fedavg` (see below), otherwise each client still trains its own model.

I didn't change anything in `src/`.

---

## Quick reference: `src/main.py` arguments

| Argument | Kind | Values | Default |
|---|---|---|---|
| `setup` | positional (1st) | `centralized`, `decentralized` | required |
| `experiment` | positional (2nd) | `classifier`, `autoencoder` | required |
| `--gs` / `--test` | flag | grid search / final test | `--gs` |
| `--collaborative` / `--no-collaborative` | flag | shared validation results / per-client results | `--collaborative` |
| `--fedavg` / `--fedsgd` | flag | Multi-epoch / Mini-batch aggregation | none (no federation) |
| `--verbose` / `--no-verbose` | flag | console printing on/off | `--verbose` |
| `--verbose-depth N` | option | integer | no limit |
