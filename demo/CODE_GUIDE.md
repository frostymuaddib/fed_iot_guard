# Demo code guide

A walkthrough of every part of the federated learning demo in `demo/`: what each file does, how the parts talk to each
other, and what each function is for. For how to run the demo and what the presets show, see `README.md` next to this file.

---

## 1. The big picture

```
 Browser (static/)                          Python (server.py + runner.py)                 Project code (src/)
 ─────────────────                          ──────────────────────────────                 ───────────────────
 index.html  ── page skeleton               server.py                                      data.py, supervised_data.py
 i18n.js     ── all Cyrillic text             Handler ── HTTP endpoints                      (reading + splitting N-BaIoT)
 style.css   ── colors, layout               Hub     ── state + event broadcast           architectures.py
 app.js      ── diagram, charts, controls        │                                           (BinaryClassifier, NormalizingModel)
     │                                           ▼                                         federated_util.py
     │  POST /api/start {config} ──────►    runner.py                                        (attacks, aggregation)
     │                                        run_federation()  ── real training ──────►   supervised_ml.py
     │  ◄────── GET /api/events (SSE) ───    emit('phase', …), emit('global_eval', …)        (test_classifier)
     │           one JSON event per step                                                   metrics.py
```

- **The training is real.** `runner.py` trains real PyTorch models on real N-BaIoT traffic, using the project's own
  functions from `src/` without modifying them. Only the size is reduced (fewer samples, smaller network, fewer rounds)
  so that a run takes 1–2 minutes.
- **Everything is simulated in one process.** The 8 "devices" are 8 model copies in one Python program, not separate
  machines. Nothing goes over a network except the events to the browser.
- **The backend narrates, the browser animates.** At every step the runner calls `emit(...)`, the server forwards that
  event to every open browser tab, and `app.js` turns it into animation, text and charts.
- **The pace is artificial.** The real computation is fast; `Control.pace()` adds pauses so that each phase is visible
  on screen. The speed slider scales these pauses.

### Files

| File | Lines | Role |
|---|---|---|
| `runner.py` | ~355 | Data loading/caching, run control (pause/stop/speed), the federated training loop, "try the model" predictions |
| `server.py` | ~205 | Web server: serves the static files, receives button clicks, streams events to the browser |
| `static/index.html` | ~60 | Empty page skeleton; every visible element is filled in by `app.js` |
| `static/i18n.js` | ~200 | Every piece of on-screen text (Serbian Cyrillic) in one object, `window.T` |
| `static/app.js` | ~930 | All browser logic: controls, SVG diagram, packet animation, charts, table, "try the model" window |
| `static/style.css` | ~280 | Colors (light and dark theme), layout, animations |
| `requirements.txt` | 7 | Python packages for the demo (torch CPU, numpy, pandas, scikit-learn, context-printer) |
| `README.md` | — | How to run it, presets, recording tips |

---

## 2. `runner.py` — the training engine

### 2.1 Setup at the top (lines 1–40)

- **Path trick** (`ROOT`, `sys.path.insert`): adds the repository's `src/` folder to Python's import path, so that the
  demo can `import data`, `import federated_util` etc. exactly like `src/main.py` does.
- **Imports from `src/`** — the demo reuses, not rewrites:
  | Imported | From | Used for |
  |---|---|---|
  | `all_devices`, `read_device_data`, `get_configuration_data`, `get_initial_splitting` | `data.py` | Reading the CSVs, choosing which devices are clients and which is the test device, train/test split |
  | `get_client_supervised_initial_splitting`, `prepare_dataloaders` | `supervised_data.py` | Turning the arrays into PyTorch DataLoaders (and flipping labels for malicious clients) |
  | `BinaryClassifier` | `architectures.py` | The neural network: 115 inputs → hidden layers → 1 output (probability of attack) |
  | `init_federated_models`, `model_poisoning`, `model_aggregation`, `federated_*` | `federated_util.py` | Creating the global + client models, applying attacks, aggregating |
  | `test_classifier` | `supervised_ml.py` | Running a model on a test set and counting right/wrong answers |
  | `BinaryClassificationResult` | `metrics.py` | Holds TP/TN/FP/FN counts and computes accuracy, F1, etc. |
- **`CACHE_PATH`, `MAX_ROWS_ATTACK`, `MAX_ROWS_BENIGN`**: where the small data cache is stored and how many rows of each
  CSV file go into it.
- **`AGGREGATIONS`**: maps the names the browser sends (`'mean'`, `'median'`, `'trimmed1'`, `'trimmed2'`) to the
  project's aggregation functions.

### 2.2 Data (lines 43–80)

- **`_subsample(arr, n)`** — keeps `n` evenly spaced rows of an array. Evenly spaced (not random) so that the order in
  time is preserved; the project splits train/test as "first part / last part", which only makes sense if the order is kept.
- **`load_demo_data(log)`** — returns the data in the project's format: a list with one dict per device, e.g.
  `{'benign': array, 'mirai_ack': array, ...}`, where every row is 115 numbers describing network traffic.
  - If `data/demo_cache.npz` exists, it is loaded (a few seconds).
  - Otherwise it reads all the N-BaIoT CSV files with the project's `read_device_data` (~40 s), shrinks them with
    `_subsample`, and saves the cache. Keys in the cache file look like `"3|mirai_syn"` (device number | traffic type).
  - It temporarily changes the working directory to the repository root because `data.py` uses relative paths.
  - `log` is a callback: the server passes a function that sends the progress messages to the browser.

### 2.3 Run control: pause / stop / speed (lines 83–132)

- **`StopRun`** — an exception raised to abort a run cleanly from deep inside the training loop.
- **`Control`** — shared between the web server (which receives button clicks) and the training thread:
  - `pause()` / `resume()` — clear / set a `threading.Event`. While it is cleared, the training thread blocks.
  - `paused` — property, true while paused.
  - `stop()` — marks the run as stopped and un-pauses it, so a paused thread wakes up and notices the stop.
  - `checkpoint()` — called often by the training loop: waits while paused, raises `StopRun` if stopped.
  - `pace(seconds)` — "sleep for this long, divided by the speed", in 50 ms slices with a checkpoint in each, so pause and
    stop react immediately.
  - `ms(seconds)` — the same duration in milliseconds, sent to the browser so its animation lasts exactly as long as the pause.
- **`PHASE`** — base duration (at 1× speed) of each visual phase: broadcast 1.4 s, train 3 s, upload 1.6 s, aggregate
  1.4 s, evaluate 1 s.

### 2.4 Helpers (lines 135–191)

- **`metrics(result)`** — converts a `BinaryClassificationResult` into a plain dict (accuracy, F1, TPR, FPR and the four
  counts) that can be sent as JSON.
- **`flat_weights(normalizing_model)`** — concatenates all weights of the network into one long vector (~20 000 numbers).
  Only the inner network (`.model`) is used, not the normalization values, which never change during training.
  Subtracting two such vectors gives a client's **update** ("how much it changed the model").
- **`project_2d(vectors, reference)`** — PCA: squashes each ~20 000-number update vector down to 2 numbers so it can be
  drawn as a point in the "map of model updates" chart. The two axes are fitted on the **honest** clients only, so
  malicious updates show up as points far away from the honest cluster. Fallbacks handle degenerate cases (fewer than
  2 honest clients, or all updates identical).
- **`build_params(cfg)`** — translates the browser's config into the same `params` object `src/main.py` builds
  (a `SimpleNamespace` with the same field names), with demo-sized values:
  | Setting | Demo value | Note |
  |---|---|---|
  | `samples_per_device` | 10 000 | |
  | `benign_prop` | 0.5 | balanced, so 50 % accuracy = random guessing |
  | `hidden_layers` | `[115, 58]` | |
  | `optimizer` | SGD, lr from UI (0.001–0.5, default 0.01) | lr also decays ×0.75 per round (`gamma_round`) |
  | `epochs` | from UI (1–5) | local passes per round |
  | `clients_devices` | every device except the test device, one per client | |
  | `data_poisoning` | `'all_labels_flipping'` if the attack is label flip | malicious clients train on inverted labels |
  | `model_poisoning` | `'cancel_attack'` if the attack is "cancel" | |
  | `model_update_factor` | "amplification" from UI | malicious updates are multiplied by this |
  | `malicious_clients` | chosen randomly with the seed (42) | same clients every time for the same settings |

### 2.5 `run_federation(...)` — one complete run (lines 198–316)

Parameters: the loaded data, the config from the browser, `emit` (function to send events), `control` (pause/stop/speed),
and `model_holder` (a dict where the latest global model is stored for "try the model").

**Preparation**
1. Turn off the project's console printer (`Ctp.deactivate()`), set random seeds so runs are reproducible.
2. `build_params(cfg)`.
3. Split the data exactly as the project's experiments do: each client device into a train part and a local test part;
   the "unknown" device's data kept entirely separate. Build DataLoaders. Label flipping for malicious clients happens
   here, inside the project's `prepare_dataloaders`.
4. `init_federated_models` creates the server's **global model** and one copy per client. The min-max normalization values
   are computed from all clients' training data.
5. `emit('setup', ...)` — tells the browser which clients exist, their device names, how many training records each has,
   which ones are malicious, the unknown device, and the number of parameters. The browser draws the diagram from this.

**`evaluate_global(round_idx)`** (inner function) — tests the global model:
- on each **honest** client's local test data (summed into one result, plus per-client accuracy);
- on the **unknown device** (`new_test_dl`), which was never used for training;
- stores a copy of the model in `model_holder` (a copy, so "try the model" can use it while the next round trains);
- emits `global_eval` with all the numbers, then pauses for the "evaluate" duration.

**Round 0** — evaluates the untrained model (≈ 50 %, coin flip) so the charts start from a baseline.

**Each round** (`for federation_round in 1..rounds`):

| Step | What the code does | Event(s) sent |
|---|---|---|
| 1. Broadcast | Nothing to compute (clients already hold the global model after the previous aggregation); remembers the global weights as `global_before` | `round_start`, `phase: broadcast` |
| 2. Local training | Creates one SGD optimizer per client with the decayed lr. Trains all clients **batch by batch in turn** (client 1 batch 1, client 2 batch 1, …) so all progress rings fill together. ~20 times per epoch it sends progress and average loss. This loop is equivalent to the project's `train_classifier`, just interleaved | `phase: train`, `train_progress` (many) |
| | Each client tests its own fresh local model on its own test data | `local_done` (local accuracies, losses) |
| 3. Upload | `model_poisoning` (project code) lets malicious clients tamper with their model (cancel attack and/or amplification). Then each client's update = its weights − `global_before`; the size (norm) of each update is computed | `phase: upload` (with sizes) |
| 4. Aggregate | `model_aggregation` (project code) combines the client models with the chosen function (mean / median / trimmed mean) into the new global model and hands copies back to the clients. The demo then computes the 2D map: all client updates, the actual aggregated update, and the honest-only mean | `phase: aggregate`, `aggregated` (points for the map) |
| 5. Evaluate | `evaluate_global(round)` | `phase: evaluate`, `global_eval`, `round_end` |

At the end: `emit('done')`. If the user pressed stop, `StopRun` is raised from inside a `checkpoint()`/`pace()` and
the loop simply ends (the server catches it).

**How the attacks work** (all in project code, chosen by `build_params`):
- *Label flipping*: malicious clients train on data where "normal" and "attack" are swapped, so they learn the opposite.
- *Amplification* (`model_update_factor`): the malicious update is multiplied, e.g. ×5, so it outweighs honest ones in a plain average.
- *Cancel attack*: malicious clients send weights equal to the global weights × (−honest/malicious), chosen so that the
  average comes out near zero, wiping the model.
- *Defenses*: median and trimmed mean look at each weight separately and ignore the extreme values, so a few outliers cannot drag the result.

### 2.6 `predict_samples(model_holder, n_benign, n_attack)` (lines 323–354)

Powers the "▶ Испробај модел" (try the model) window.
1. Takes the latest global model from `model_holder` (error if no run has started).
2. Picks `n_benign` random normal records and `n_attack` attack records of the **unknown** device, using different attack
   types where possible, and shuffles them.
3. Runs them through the model: `scores` is the probability of "attack" (0–1) for each; `normalized` is the 115 inputs
   after min-max scaling, i.e. what the network actually sees (used for the little bar strips in the UI).
4. Returns, per record: the true type, whether it is an attack, the score, whether the model was correct (score > 0.5
   means "attack"), and the 115 scaled features.

---

## 3. `server.py` — the web server

Uses only Python's standard library (`http.server`), no Flask or similar.

### 3.1 `Hub` — the demo's state

One global instance, `hub`. It holds:
- `subscribers` — one queue per open browser tab; every event is put into every queue.
- `history` — all events of the current run (except the very frequent `train_progress`). When a tab connects late or is
  reloaded, the history is replayed so it shows the same picture as the others.
- `data`, `data_status` — the loaded dataset and `'loading'` / `'ready'` / `'error: …'`.
- `control`, `thread` — the `Control` object and the background thread of the current run.
- `run_id`, `server_id` — combined into a `run_key` on each event, so the browser can tell runs apart (also across server restarts).
- `model_holder` — the latest global model, for "try the model".

Methods:
- **`emit(kind, **payload)`** — builds an event `{type, run_key, ...}`, stores it in history, pushes it to all subscribers.
  This is the `emit` that `runner.py` receives.
- **`subscribe()` / `unsubscribe(q)`** — add/remove a browser tab's queue (subscribe first replays history).
- **`status()`** — a summary for the browser: data status, running, paused, speed, whether a model exists, device names.
- **`load_data()`** — runs once at startup in a background thread; calls `runner.load_demo_data`, forwarding progress messages as `log` events.
- **`start(cfg)`** — stops any current run, resets history and model, creates a new `Control`, and starts
  `runner.run_federation` in a new background thread. The thread reports `run_start`, then `stopped` or `error` if
  applicable, and finally a `status` event saying it is no longer running.
- **`stop()`** — signals stop and waits up to 5 s for the thread to finish.

All shared state changes are guarded by `self.lock` because several threads (HTTP requests, training, data loading) touch it.

### 3.2 `Handler` — the HTTP endpoints

| Method + path | What it does |
|---|---|
| `GET /` and `GET /<file>` | Serves files from `static/` (with a check that the path does not escape that folder; caching disabled so edits show up on reload) |
| `GET /api/status` | Returns `hub.status()` as JSON |
| `GET /api/events` | **Server-Sent Events** stream: the connection stays open and each event is written as `data: {json}`. A keep-alive comment is sent every 15 s of silence. On disconnect the tab is unsubscribed |
| `POST /api/start` | Body = config from the controls; starts a run |
| `POST /api/pause`, `/api/resume`, `/api/stop` | Control the current run |
| `POST /api/speed` | Body `{speed}`; changes speed live |
| `POST /api/predict` | Body `{n_each}` (clamped 1–6); returns `predict_samples` output |

After every control POST the new status is both broadcast as an event and returned in the response.
`log_message` is overridden to keep the console quiet.

### 3.3 Startup (`if __name__ == '__main__'`)

Parses `--port` (default 8000) and `--host` (default 127.0.0.1, i.e. only this computer), starts data loading in the
background, and serves forever with a threaded server (each browser connection gets its own thread, needed because
event streams stay open).

---

## 4. `static/index.html` — page skeleton

Contains only empty containers with IDs that `app.js` fills:
- a tiny inline script that applies the saved theme (or `?theme=light`) **before** the page draws, avoiding a flash;
- header: `#title`, `#subtitle`, status pill `#status`, theme button `#theme`;
- left: the big SVG `#diagram` (1000×640 coordinate space), the five-step list `#steps`, `#diagram-legend`;
- right column: `#controls`, narration (`#round-label`, `#narration`), four chart cards (`#chart-clients`,
  `#chart-unseen`, `#chart-norms`, `#chart-scatter`);
- bottom: a collapsible results table;
- `#tooltip` used by charts;
- loads `i18n.js` first (defines `window.T`), then `app.js`.

---

## 5. `static/i18n.js` — all on-screen text

A single object `window.T`. To change any wording, edit only this file. Sections:

| Key | Contents |
|---|---|
| `title`, `subtitle`, `pageTitle`, `lang`, `themeToggle` | Header texts |
| `status` | Status pill: loading, ready, running, paused, done, stopped, error |
| `controls` | Labels of every control and button |
| `presets`, `presetsShort` | Full and short scenario names (short ones appear in chart legends) |
| `custom` | Pieces used to build names of custom runs ("злонамерна", "стопа", "еп.") |
| `lrOptions` | Labels of the learning-rate choices (keys must match `LRS` in `app.js`) |
| `attacks`, `aggregations`, `aggShort` | Names of attack types and aggregation methods |
| `diagram` | Labels on the diagram and its legend |
| `steps` | The five phases (key + label); keys match the backend's phase names |
| `narration` | The explanatory sentence shown for each phase, with variants for attack scenarios and each aggregation method |
| `charts` | Chart titles, notes, axis labels, table headings |
| `predict` | Texts of the "try the model" window (`{round}`, `{device}`, `{ok}`, `{n}` are filled in by code) |
| `traffic` | Names of the traffic types (benign, Mirai and Gafgyt attacks) |
| `devices` | The 9 device names, **in the same order as `all_devices` in `src/data.py`** |

Brand names (Danmini, Mirai, FedAvg…) are intentionally left in Latin script.

---

## 6. `static/app.js` — the browser logic

Wrapped in `(() => { ... })()` so nothing leaks into the global scope. Sections in file order:

### 6.1 Helpers (lines 7–35)
- `svg(tag, attrs, parent)` / `html(tag, attrs, children)` — tiny functions to create SVG / HTML elements in one line.
- `pct(v, d)` — `0.973` → `"97%"`.
- `store.get/set` — `localStorage` wrapped in try/catch (works even where storage is blocked).
- `cssVar`, `ease` (smooth start/stop curve for animations), `post(path, body)` (JSON POST to the server).

### 6.2 Constants and state (lines 37–63)
- `DEVICE_TYPES` — which icon each of the 9 devices gets (doorbell, thermostat, baby monitor, camera, webcam).
- `SPEEDS` — the 8 slider positions (0.25× … 4×). `LRS`, `DEFAULT_LR` — learning-rate choices.
- `PRESETS` — the three scenarios: normal (0 malicious, mean), attack (2 malicious, label flip, ×5, mean), defense (same attack, median).
- `MAX_RUNS = 3` — how many runs are kept in the charts for comparison (one color each).
- `state` — everything the page knows: server status, current phase and round, the `setup` event, current run key,
  saved runs (from `localStorage`), how the run ended, latest update sizes and map points.

### 6.3 Header and status (lines 65–94)
Fills in the title texts, wires the theme button (toggles `data-theme`, remembers it, redraws charts so colors update).
`renderStatus()` picks the status pill text/color from `state` and refreshes button states.

### 6.4 Controls (lines 96–261)
- **`buildControls()`** — creates the scenario dropdown, the "advanced settings" section (rounds, number of malicious
  clients, attack type, amplification, aggregation, learning rate, local epochs, unknown device), the speed slider and
  the buttons (Start, Pause, Stop, Try the model, Clear comparison). Restores the last used values from `localStorage`.
  Wires the events:
  - choosing a preset fills in its values; changing an attack/aggregation field switches the preset to "custom";
  - changing rounds / lr / epochs / unknown device redraws the idle diagram;
  - moving the speed slider sends `/api/speed` live;
  - **Space** = start or pause/resume (ignored while typing in a field; Escape closes the try-the-model window).
- `applyPreset`, `syncEnabled` (attack fields disabled when there are 0 malicious clients), `currentSpeed`, `showSpeed`, `saveControls`.
- **`readConfig()`** — reads and clamps all control values into the config sent to `/api/start`, and builds the run's
  display names: full `label` and short `short` (non-default lr/epochs are appended, e.g. "Нормално · стопа 0,5").
- `startRun()`, `togglePause()`, `updateButtons()` (enables/disables buttons according to status).

### 6.5 Narration (lines 263–295)
- `buildSteps()` — the numbered list of 5 phases.
- `setPhase(phase)` — highlights the current step and updates the narration.
- `narrate()` — chooses the explanatory sentence from `T.narration` depending on loading/ended/phase, whether there are
  malicious clients, the attack type and the aggregation method; also writes "Рунда X / Y".

### 6.6 Diagram (lines 297–460)
- `D` — geometry: server in the center-left, clients on an ellipse around it.
- `icon(type, parent)` — draws the small line icons for each device type.
- `defaultSetup()` — a placeholder setup (all honest) so the diagram is visible before any run.
- **`buildDiagram(setup)`** — clears and redraws the SVG: link lines, one node per client (background circle,
  progress ring, icon, "data stays here" database icon, number + name, a sub-label for local accuracy, a ⚠ badge if
  malicious), the server box (title, aggregation method, global accuracy), and the unknown device on the right with
  its dashed test link. Stores references to all parts it will update later in `dg`.
- `buildDiagramLegend()` — color legend under the diagram.
- **`animatePackets(list, dur)`** — moves colored dots along the links over `dur` ms using `requestAnimationFrame`,
  with a small delay between clients for a "wave" effect. A token cancels the previous animation when a new one starts.
- `setRing(i, frac)` — fills client `i`'s progress ring to `frac` (0–1).

### 6.7 Run bookkeeping (lines 457–473)
Every run is a record `{key, slot (color 1–3), label, short, rounds, clients: [[round, acc]...], unseen: [...]}`
saved in `localStorage`, so charts survive a page reload and earlier runs can be compared.
`startRunRecord` replaces an earlier run with the same name (instead of duplicating it) and drops the oldest when more than 3.

### 6.8 Charts and table (lines 475–715)
- `showTip` / `hideTip` — the hover tooltip, kept inside the window.
- `chartShell(id, title, note)` — common frame for each chart card (title, note, legend, SVG).
- **`lineChart(id, title, field)`** — accuracy per round, one line per saved run, with a "random guessing" mark at 50 %,
  labels at the line ends (spread apart when they would overlap) and a hover crosshair showing every run's value.
  Used twice: accuracy on the clients' devices, and on the unknown device.
- **`normsChart()`** — bar chart of each client's update size in the latest round; malicious bars are red with ⚠ and their value.
- **`scatterChart()`** — the 2D map (from `project_2d`): honest clients as blue dots, malicious as red ✕, the new global
  model as a ring. Shows visually whether the result lands among the honest clients (median) or is dragged away (mean under attack).
- `niceMax`, `fmtNum`, `fmtTick` — round axis maximums and format numbers with a decimal comma.
- `renderTable()` — the collapsible table: one row per round, two columns (clients / unknown device) per run.
- `renderCharts()` — redraws all of the above.

### 6.9 Handling server events — `handle(ev)` (lines 717–820)
The heart of the front end: one `switch` over the event type.

| Event | What the browser does |
|---|---|
| `status` | Updates the status pill, buttons and narration; redraws the idle diagram once data is ready |
| `log` | Shows data-loading progress in the narration |
| `run_start` | Resets the page for a new run and creates its run record |
| `setup` | Redraws the diagram with the real clients (malicious ones marked) |
| `round_start` | Updates the round number |
| `phase` | Highlights the step; toggles CSS animation classes (server pulsing while aggregating, clients training, unknown device testing). **broadcast**: blue packets server → clients, rings reset. **upload**: packets clients → server, green for honest, red for malicious, **dot size grows with update size**; updates the bar chart. **evaluate**: one packet server → unknown device |
| `train_progress` | Fills all progress rings |
| `local_done` | Rings full; shows "локални модел 97%" under each client (red if below 50 %) |
| `aggregated` | Updates the 2D map |
| `global_eval` | Enables "try the model"; updates the accuracy on the server box and the unknown device; adds the point to the run's lines; redraws line charts and table |
| `done` / `stopped` / `error` | Stops all animations, clears the step highlight, shows the final text |

### 6.10 "Try the model" window (lines 822–913)
- `buildPredict()` — builds the hidden modal: header row, list, summary, "new records" and "close" buttons.
- `openPredict` / `closePredict` / `predictOpen`.
- `featureStrip(values)` — draws the 115 scaled inputs as 115 thin bars ("what the model sees").
- **`runPredict()`** — calls `/api/predict`, then reveals each record one by one: true traffic type chip, the bar strip,
  a meter filling to the attack probability (with the 0.5 threshold mark), the verdict (НАПАД / НОРМАЛНО) and ✓ / ✗.
  Finally "Тачно препознато: X од 8". A token makes sure that closing or re-running stops the previous reveal.
  With `?try=1` in the address it opens immediately and draws everything without animation (used for screenshots).

### 6.11 Connection and startup (lines 915–933)
- `connect()` — opens the `EventSource('/api/events')` stream; every message goes to `handle`. The browser reconnects
  automatically if the server restarts, and the history replay restores the picture.
- Init sequence: build the predict window, controls, steps, legend, placeholder diagram, empty charts, status, narration; connect.

---

## 7. `static/style.css` — appearance

| Section | Contents |
|---|---|
| `:root` / `[data-theme="dark"]` | Color tokens for both themes: page/surface/text colors, three series colors for the compared runs, `--model` (blue, global model), `--update` (green, honest updates), `--critical` (red, malicious — always paired with ⚠ and a label, not color alone) |
| header | Title, status pill (with a colored dot per state), theme button |
| layout | Grid: large diagram on the left, controls/narration/charts on the right, table below; designed for 1920×1080 |
| diagram | Node, link, packet, ring and label styles; animations: rotating dashed ring while the server aggregates, pulsing clients while training, highlight on the unknown device while testing |
| controls | Fields, selects, speed slider, buttons |
| narration | Round label and narration text |
| charts | Grid lines, ticks, lines, markers, direct labels, legends, tooltip |
| table | Results table |
| "try the model" | Modal, rows sliding in, chips, meter, verdict colors |

---

## 8. One run, end to end

1. Server starts → `Hub.load_data` reads the cache in a background thread → `status: ready` is pushed to the page.
2. User picks "Напад + одбрана (медијана)" and presses **Покрени** → `readConfig()` → `POST /api/start`.
3. `Hub.start` launches `run_federation` in a thread → `run_start`, `setup` → the diagram is redrawn with 2 clients marked ⚠.
4. Round 0 evaluation → both accuracy lines start at ~50 %.
5. Each round: `phase: broadcast` (blue dots out) → `train_progress` (rings fill) → `local_done` (malicious clients show
   low local accuracy, because they learned the flipped labels) → `phase: upload` (two big red dots, tall red bars) →
   `aggregated` (red ✕ far from the blue cluster, the result ring stays among the blue) → `global_eval` (~96 %).
6. `done` → status "Завршено". The run's line stays in the charts for comparison with the next preset.
7. **Испробај модел** → `POST /api/predict` → 8 records of the unknown device judged by the final global model.

---

## 9. Where to change things

| To change… | Edit |
|---|---|
| Any visible text | `static/i18n.js` |
| Training size, network, default lr, sample counts | `build_params` in `runner.py` |
| How long each animated phase lasts | `PHASE` in `runner.py` |
| Rows kept in the cache | `MAX_ROWS_*` in `runner.py`, then delete `data/demo_cache.npz` so it is rebuilt |
| Preset scenarios | `PRESETS` in `app.js` and `presets`/`presetsShort` in `i18n.js` |
| Learning-rate choices | `LRS` in `app.js` and `lrOptions` in `i18n.js` (keys must match) |
| Colors | Tokens at the top of `style.css` (both themes) |
| Port / host | `--port` / `--host` when starting `server.py` |

## 10. Things worth knowing

- The default unknown device (SimpleHome camera 1003) has a near-identical sibling (SimpleHome camera 1002) among the
  clients, so accuracy on it is especially high. Choosing a different unknown device in the advanced settings gives a
  harder test.
- Accuracies on the clients' devices are measured on **honest** clients only (malicious clients' test data is not used).
- Seed 42 means the same settings give the same result and the same malicious clients every time.
- `train_progress` events are not stored in history, so a reloaded page shows the rings only from the next update.
- The 2D map is a projection: distances are indicative, not exact.
