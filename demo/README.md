# Federated learning demo (browser dashboard)

An illustrative, real-time visualization of the federated training in this repository, made for presentations and screen recordings.
The training is real (N-BaIoT data, the project's own models, poisoning attacks and aggregation functions from `src/`), only scaled
down so that a run takes about 1–2 minutes. The UI text is in Serbian (Cyrillic) and lives entirely in `static/i18n.js`.

## Run

From the repository root (the `data/N-BaIoT/` dataset must be extracted as described in the main README):

```bash
.venv/bin/python demo/server.py            # then open http://localhost:8000
.venv/bin/python demo/server.py --port 8765
```

The first start reads all CSV files (~40 s) and writes a small cache, `data/demo_cache.npz` (~170 MB, gitignored like the rest of `data/`).
Later starts load in a few seconds.

## What it shows

- 8 IoT devices (clients) around the server, plus a 9th "unknown" device that never takes part in training and is only used for testing.
- Each round: 1) the server sends the global model, 2) local training (progress rings), 3) clients upload model updates (packet size ∝ update size),
  4) aggregation, 5) evaluation of the new global model.
- Charts: global model accuracy on the clients' devices and on the unknown device (up to 3 runs overlaid for comparison),
  update size per client, and a 2D map (PCA) of the client updates with the resulting global model.

## Try the model

"▶ Испробај модел" sends 8 random real records of the unknown device (4 normal, 4 attacks of different types) through the
current global model and shows, for each one, the true label, the 115 scaled inputs, the model's attack probability and its
verdict (✓ / ✗). After a normal run it gets nearly all right; after the attack without defense nearly all wrong.
Backend: `predict_samples` in `runner.py`, served at `POST /api/predict`.

## Scenarios (presets)

| Preset | Setup | Typical result |
|---|---|---|
| Нормално федеративно учење | 8 honest clients, mean (FedAvg) | 50% → ~97% in 2–3 rounds |
| Напад: затровани клијенти, без одбране | 2 malicious clients flip their labels and amplify updates ×5, mean | accuracy collapses to ~2% |
| Напад + одбрана (медијана) | same attack, coordinate-wise median | ~96%, attack ignored |

"Напредна подешавања" exposes rounds, number of malicious clients, attack type (label flipping or model cancelling),
amplification, aggregation (mean, median, trimmed mean) and the unknown device.

## Recording tips

- Space = pause / resume. Speed slider (0.25×–4×) works live.
- Run the three presets one after another: the accuracy charts keep the previous runs for comparison ("Обриши поређење" clears them).
- Designed for 1920×1080; dark theme by default, light theme with the ◐ button or `?theme=light`.

## Demo-specific settings (vs. the paper)

Set in `runner.py` → `build_params`: 10 000 samples per device, balanced classes (`benign_prop=0.5`), hidden layers `[115, 58]`,
1 local epoch per round, lr 0.01 (the paper's 0.5 learns everything in the first round, which is not visible), seed 42.
