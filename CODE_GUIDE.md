# Project code guide

A walkthrough of the original research code in `src/`: what each file does, how the parts call each other, and what each
function is for. It also covers the files around it (notebooks, results folders, PyCharm run configurations).
For how to install and run the project, see `README.md`. For the browser demo built on top of this code, see
`demo/CODE_GUIDE.md`.

---

## 1. The big picture

```
 main.py  ── reads the command line, defines ALL hyper-parameters, builds the list of "configurations"
    │
    │  read_all_data()  (data.py) ── all N-BaIoT CSV files → one dict of arrays per device
    │
    ├── --gs   ──► grid_search.py   run_grid_search()        try every hyper-parameter combination,
    │                 │                                      score it on validation data, save JSON
    │                 └─► *_experiments.py  local_*_train_val()   (one model, one client, one fold)
    │
    └── --test ──► test_hparams.py  test_hyperparameters()   train with the chosen hyper-parameters,
                      │                                      score it on test data, save JSON
                      └─► *_experiments.py
                            local_*_train_test()     no collaboration (or centralized)
                            fedavg_*_train_test()    federated: average after every round of local epochs
                            fedsgd_*_train_test()    federated: average after every mini-batch

 *_experiments.py use:
    supervised_data.py / unsupervised_data.py   arrays → PyTorch DataLoaders
    architectures.py                            the neural networks
    supervised_ml.py / unsupervised_ml.py       training and testing loops
    federated_util.py                           aggregation (mean, median, …) and attacks
    metrics.py                                  TP/TN/FP/FN → accuracy, F1, …
    print_util.py, saving.py                    console tables, JSON results
```

- **Everything is a simulation in one process.** "Clients" are lists of models and DataLoaders in one Python program.
  Federated learning is simulated by copying weights between these models; nothing goes over a network.
- **The task**: decide, from 115 numbers describing a short window of a device's network traffic, whether the device is
  behaving normally (*benign*) or is infected and taking part in an attack (Mirai or Gafgyt botnet traffic).
- **Two approaches**, chosen with the `experiment` argument:
  - `classifier` (supervised) — a neural network trained on labelled benign **and** attack traffic; outputs the
    probability of "attack".
  - `autoencoder` (unsupervised / anomaly detection) — a network trained on benign traffic **only**, to reproduce its
    input. Traffic it reproduces badly (high *reconstruction error*, above a *threshold*) is flagged as an attack.
- **Two phases**, chosen with `--gs` / `--test`:
  - *grid search* picks hyper-parameters (layer sizes, weight decay) using train/validation data only;
  - *test* trains with the chosen hyper-parameters (copied by hand into `main.py`) and measures on held-out test data.
- **Configurations**: there are 9 devices. A typical configuration is "8 clients, each owning one device; the 9th device
  is never seen during training and is used to test how well the model generalizes to a *new* device". Experiments are
  repeated for all 9 choices of the unseen device and, in test mode, re-run 5 times with different randomness.
- **Naming**: what the publication calls *Multi-epoch aggregation* is `fedavg` in the code, and *Mini-batch aggregation*
  is `fedsgd` (see `README.md`).

### Files

| File | Lines | Role |
|---|---|---|
| `src/main.py` | 230 | Command-line arguments, every hyper-parameter, the configurations, dispatch to grid search / test |
| `src/data.py` | 161 | Device list, reading the CSVs, splitting data into train/test/folds, resampling |
| `src/supervised_data.py` | 141 | Labelled datasets and DataLoaders for classifiers (incl. label-flipping attack) |
| `src/unsupervised_data.py` | 140 | Benign-only training sets and per-traffic-type test sets for autoencoders |
| `src/architectures.py` | 73 | `BinaryClassifier`, `SimpleAutoencoder`, `Threshold`, `NormalizingModel` |
| `src/ml.py` | 39 | Computing normalization values (min-max etc.) and putting them into models |
| `src/supervised_ml.py` | 124 | Training and testing classifiers (normal and fedsgd variant) |
| `src/unsupervised_ml.py` | 195 | Training autoencoders, reconstruction errors, thresholds, testing |
| `src/federated_util.py` | 194 | Aggregation functions, s-resampling, model-poisoning attacks, federated model setup |
| `src/supervised_experiments.py` | 179 | Full classifier experiments: local, fedavg, fedsgd |
| `src/unsupervised_experiments.py` | 207 | Full autoencoder experiments: local, fedavg, fedsgd |
| `src/grid_search.py` | 121 | Grid search with cross-validation, per client or per configuration |
| `src/test_hparams.py` | 105 | Final test runs with repeated random re-runs |
| `src/metrics.py` | 100 | `BinaryClassificationResult`: counts and metrics |
| `src/print_util.py` | 80 | Aligned console tables |
| `src/saving.py` | 51 | Writing results as JSON into numbered folders |

---

## 2. Shared vocabulary

### 2.1 Data shapes (`data.py`, lines 39–41)

| Name | Type | Meaning |
|---|---|---|
| `DeviceData` | `Dict[str, np.ndarray]` | One device's traffic, by type: `{'benign': array, 'mirai_ack': array, …, 'gafgyt_udp': array}`. Each array has one row per traffic sample and 115 columns |
| `ClientData` | `List[DeviceData]` | All devices owned by one client (usually one device; in the centralized setup, eight) |
| `FederationData` | `List[ClientData]` | One entry per client |

Device numbers (0–8) are positions in `all_devices`. Labels for the classifier are `0` = benign, `1` = any attack.

### 2.2 `params`

Every experiment function receives `params`, a `SimpleNamespace` (an object whose fields are read as `params.lr`,
`params.epochs`, …). It is built by merging, in this order: `common_params` + the classifier/autoencoder params +
`poisoning_params` (+ `federation_params` in test mode) from `main.py`, then the configuration
(`clients_devices`, `test_devices`), then the hyper-parameters being tried or tested (`hidden_layers`, `optimizer_params`).
In federated test runs `malicious_clients` is added per re-run. A later dictionary overrides an earlier one
(e.g. fedsgd's `train_bs: 8` overrides the classifier's `64`).

### 2.3 How one device's data is split

Each array of each device is split **in order** (not shuffled), because consecutive rows are strongly correlated in time
(see `Correlations.ipynb`); a random split would put near-copies of test rows into training.

```
 ┌──────────────────────── train_val 79 % ────────────────────────┬─ unused 1 % ─┬──── test 20 % ────┐
 │                                                                 │   (a gap)    │                   │
 └─────────────────────────────────────────────────────────────────┴──────────────┴───────────────────┘
 grid search:   train_val is cut into 5 consecutive folds (5-fold cross-validation, KFold without shuffling)
 test, classifier:   all of train_val is used for training
 test, autoencoder:  benign train_val → first 50 % training, last 50 % for computing the threshold
```

For autoencoders, only the **benign** data goes into train_val; all attack data goes to the test part
(`get_client_unsupervised_initial_splitting`).

After splitting, every part is **resampled** to a fixed size (`samples_per_device = 100 000` is the size of the whole
"device", so e.g. the test part gets 20 000 rows) with a fixed proportion of benign rows (`benign_prop`). Attack rows are
divided equally among the device's attack types (10 types, or 5 for the two devices that have no Mirai data).
If a device has too few rows, rows are repeated (upsampling); if it has too many, a random subset is taken.

---

## 3. `main.py` — the entry point

### 3.1 Command line (lines 189–230)

| Argument | Values | Meaning |
|---|---|---|
| 1st positional `setup` | `centralized` / `decentralized` | One client with all 8 devices' data, or one client per device |
| 2nd positional `experiment` | `classifier` / `autoencoder` | Supervised or unsupervised approach |
| `--gs` / `--test` | default `--gs` | Grid search or final test |
| `--collaborative` / `--no-collaborative` | default collaborative | Grid search: choose hyper-parameters per configuration (sum of all clients' results) or per client. Test: allows federation; without it, each client trains alone |
| `--fedavg` / `--fedsgd` | default none | Federated algorithm in test mode (none = no federation) |
| `--verbose` / `--no-verbose` | default verbose | Turn all console output on/off |
| `--verbose-depth n` | integer | Print only up to `n` nested sections (rounds → clients → epochs …) |

Then it calls `main(experiment, setup, federated, test, collaborative)`.

### 3.2 `main(...)` — the hyper-parameters (lines 13–104)

All settings are hard-coded dictionaries; to change an experiment you edit this file.

**`common_params`** (lines 18–49)

| Key | Value | Meaning |
|---|---|---|
| `n_features` | 115 | Inputs per sample |
| `normalization` | `'min-max'` | Scale every feature to 0–1 using min/max of the training data |
| `test_bs` | 4096 | Batch size for testing |
| `p_test`, `p_unused` | 0.2, 0.01 | Proportions of each array for test and for the gap; `p_train_val` = 0.79 is computed |
| `val_part` | `None` → 1/`n_splits` = 0.2 | Validation share of train_val in grid search |
| `n_splits` | 5 | Cross-validation folds (1 = single split) |
| `n_random_reruns` | 5 | Repetitions of each test run |
| `cuda` | `False` | CPU only (the author found it faster) |
| `benign_prop` | 0.0787 | Share of benign rows after resampling (the author also ran 0.5 and 0.95, see results folders) |
| `samples_per_device` | 100 000 | Total rows per device after resampling |

**`autoencoder_params` / `classifier_params`** (lines 56–70): ELU activation, SGD optimizer, batch size 64, a `StepLR`
learning-rate scheduler, epochs (autoencoder 120, lr halved every 20 epochs; classifier 4, lr halved every epoch).
Autoencoders also have `threshold_part` 0.5 and `quantile` 0.95 (threshold = 95th percentile of benign reconstruction
errors; `None` would mean mean + standard deviation).

**`federation_params`** (lines 74–91): `aggregation_function` (default `federated_averaging`; can be swapped for
`federated_median`, `federated_trimmed_mean_1/2`), `resampling` (`None` or an integer *s* for s-resampling), plus:
- fedavg: `federation_rounds` 30, `gamma_round` 0.75 (learning rate × 0.75 every round);
- fedsgd: `train_bs` 8 (smaller batches, since every client's batch is aggregated; note the TODO on line 76).

**`poisoning_params`** (lines 93–104): attack settings, **off by default** (`n_malicious: 0`).
`data_poisoning` (`'all_labels_flipping'`, `'benign_labels_flipping'`, `'attack_labels_flipping'`) with `p_poison`
(share of labels flipped), `model_poisoning` (`'cancel_attack'`, `'mimic_attack'`) and `model_update_factor`
(malicious updates multiplied by this).

### 3.3 Configurations (lines 106–128)

| Setup | Name in code | Clients | Test ("new") devices | Count |
|---|---|---|---|---|
| decentralized + collaborative | `decentralized_configurations` | 8 clients × 1 device | the 9th device | 9 |
| decentralized + no-collaborative | `local_configurations` | 1 client × 1 device | the other 8 devices | 9 |
| centralized | `centralized_configurations` | 1 client × 8 devices | the 9th device | 9 |

### 3.4 Dispatch (lines 130–186)

Reads all data (`read_all_data`), then for the chosen experiment:
- **test**: defines `configurations_params`, one dict of best hyper-parameters per configuration (found with the grid
  search and copied here by hand), and calls `test_hyperparameters(...)`;
- **grid search**: defines `varying_params` (the candidate values) and calls `run_grid_search(...)`.

The `splitting_function` passed along is the supervised or unsupervised initial split (section 2.3).

---

## 4. `data.py` — reading and splitting

- **Constants** (lines 9–41): `all_devices` (the 9 device names; **this order defines device numbers everywhere**),
  `mirai_devices` (7 devices; Ennio doorbell and Samsung webcam have no Mirai data), the attack names, file paths under
  `data/N-BaIoT/`, `multiclass_labels` (a 0–10 label per traffic type, only used by the unused multiclass option).
- **`device_names(ids)`** — `[0, 1]` → `"Danmini_Doorbell, Ecobee_Thermostat"`, for printing.
- **`read_device_data(id)`** / **`read_all_data()`** — read every CSV of one / all devices with pandas into `DeviceData`.
  Slow (all files, several GB).
- **`get_client_data(all_data, devices)`** — picks those devices' data → `ClientData`.
- **`get_configuration_data(all_data, clients_devices, test_devices)`** — returns (data of every client, data of the
  test devices).
- **`split_client_data(data, p_second_split, p_unused)`** — the ordered split of section 2.3: first part / gap /
  last part, applied to every array. **`split_clients_data`** does it for every client.
- **`split_client_data_current_fold(data, n_splits, fold)`** — cross-validation: returns training and validation
  parts for fold number `fold`.
- **`get_initial_splitting(splitting_function, clients_data, p_test, p_unused)`** — applies the supervised or
  unsupervised initial split to every client → (train_val, test).
- **`get_benign_attack_samples_per_device(p_split, benign_prop, samples_per_device)`** — how many benign and attack rows
  one device should have in a split of share `p_split`. Example: test part (0.2) with benign_prop 0.0787 → 1 574 benign,
  18 426 attack.
- **`resample_array(arr, n)`** — returns exactly `n` rows: the whole array repeated as many full times as fits, then
  random rows without repetition. The random seed is fixed to 0 here (same rows every time) and reset afterwards.

---

## 5. `supervised_data.py` — DataLoaders for classifiers

- **`get_target_tensor(key, arr, …, poisoning, p_poison)`** — label column: 0 for `'benign'`, 1 otherwise. **Label
  flipping attack** lives here: for a malicious client, a share `p_poison` of the labels (all, only benign, or only
  attack, depending on `poisoning`) is inverted.
- **`get_dataset(data, benign_n, attack_n, …)`** — resamples each array (section 2.3), turns it into tensors with labels
  and concatenates everything into one `TensorDataset`.
- **`get_train_dl` / `get_test_dl`** — wrap a dataset in a `DataLoader` (training: shuffled, batch `train_bs`;
  test: in order, batch `test_bs`).
- **`get_train_dls` / `get_test_dls`** — the same for every client; poisoning only for ids in `malicious_clients`.
- **`get_client_supervised_initial_splitting`** — the train_val / test split for one client.
- **`prepare_dataloaders(train, local_test, new_test, params, federated)`** — used in test mode. Returns:
  one training loader per client, one local test loader per client, and one loader for the new (unseen) device(s).
  Poisoning is applied only when `federated=True`.

## 6. `unsupervised_data.py` — DataLoaders for autoencoders

- **`get_benign_dataset(data, n)`** — benign rows only (no labels) → dataset.
- **`get_test_datasets(test_data, benign_n, attack_n)`** — one dataset **per traffic type** (`'benign'`, `'mirai_ack'`, …),
  so that results can be printed per attack. Same equal division of attack rows as in section 2.3.
- **`get_train_dl`, `get_val_dl`, `get_test_dls_dict`** and their plural versions — wrap the above for one / all clients.
- **`get_client_unsupervised_initial_splitting`** — splits only the benign data into train_val / test; attack data goes
  entirely to the test side.
- **`prepare_dataloaders(train_val, local_test, new_test, params)`** — splits train_val into training and threshold data
  (`threshold_part`), and returns: training loaders, threshold loaders, local test loader dicts, new-device test loader dict.

---

## 7. `architectures.py` — the networks

- **`BinaryClassifier(activation_function, hidden_layers)`** — fully connected network: 115 inputs → each size in
  `hidden_layers` (with ELU after each) → 1 output → sigmoid (a probability 0–1; > 0.5 means "attack").
  `hidden_layers = []` gives a plain logistic regression.
- **`SimpleAutoencoder(activation_function, hidden_layers)`** — 115 inputs → hidden layers → 115 outputs. Trained to
  output its own input; e.g. `[29]` squeezes the 115 numbers into 29 and back.
- **`NormalizingModel(model, sub, div)`** — wraps either network so that inputs are normalized inside the model:
  `forward(x) = model((x − sub) / div)`. `sub`/`div` are stored as non-trainable parameters, so they travel with the model
  when it is copied or aggregated. `normalize(x)` is used by the autoencoder loss (it compares output to the
  *normalized* input). `set_sub_div` replaces them.
- **`Threshold(value)`** — wraps the autoencoder's threshold as a module, only so that the same aggregation functions
  used for models can average thresholds too.

## 8. `ml.py` — normalization values

- **`get_sub_div(data, normalization)`** — `'min-max'`: sub = column minimum, div = maximum − minimum;
  `'0-mean 1-var'`: mean and standard deviation; `'none'`: 0 and 1.
- **`set_model_sub_div` / `set_models_sub_divs`** — compute these from a client's training data and store them in its model.

---

## 9. `supervised_ml.py` — training and testing classifiers

- **`optimize(model, data, label, optimizer, criterion, result)`** — one gradient step on one batch; optionally counts
  correct/incorrect predictions into `result`.
- **`train_classifier(model, params, loader, lr_factor)`** — standard training: binary cross-entropy loss, a fresh
  optimizer with lr × `lr_factor`, `StepLR` scheduler, `params.epochs` passes over the data, progress table every 1000 batches.
- **`train_classifiers_fedsgd(global_model, models, dls, params, epoch, lr_factor, mimicked_client_id)`** — one epoch of
  *mini-batch aggregation*: the clients' loaders are walked in lockstep (`zip(*dls)`); after **every** batch each client
  takes one step, attacks are applied, the models are aggregated and the global model is copied back. Returns the new
  global and client models.
- **`test_classifier(model, loader)`** — predictions without gradients → `BinaryClassificationResult`.
- **`multitrain_classifiers(trains, params, lr_factor)`** — trains a list of `(title, loader, model)` with printed
  section headers.
- **`multitest_classifiers(tests)`** — tests a list of `(title, loader, model)`, prints each, returns the **sum** of
  the results (so the accuracy is over all tested samples together).

## 10. `unsupervised_ml.py` — training and testing autoencoders

- **`optimize`** — one step; loss = mean squared error between output and normalized input; returns per-sample losses.
- **`train_autoencoder(model, params, loader, lr_factor)`** — like `train_classifier`; prints statistics of the losses
  per epoch.
- **`train_autoencoders_fedsgd(...)`** — the mini-batch-aggregation version (same idea as for classifiers).
- **`compute_reconstruction_losses(model, loader)`** — reconstruction error of every sample, as one tensor.
- **`compute_threshold_value(losses, quantile)`** — the `quantile` of the losses (e.g. the value 95 % of benign samples
  stay under), or mean + std when `quantile` is `None`.
- **`compute_thresholds(opts, quantile)`** — for each `(title, threshold_loader, model)`: errors on benign threshold
  data → `Threshold`.
- **`count_scores(predictions, is_attack)`** — since every test loader contains one traffic type, all samples share the
  same truth; "flagged" counts become TP/FN for attack data, FP/TN for benign.
- **`test_autoencoder(model, threshold, loaders)`** — for each traffic type: errors → flagged if above threshold →
  counts; prints one table row per type; returns the total.
- **`multitrain_autoencoders`, `multitest_autoencoders`** — list versions, as for classifiers.

---

## 11. `federated_util.py` — aggregation and attacks

All aggregation functions take `(global_model, models)` and write the combined weights into `global_model`. They work
**weight by weight**: for every single number in the network they look at the 8 clients' values.

| Function | Result for each weight |
|---|---|
| `federated_averaging` | Mean of the clients' values (FedAvg-style) |
| `federated_median` | Median (for an even number of clients, the mean of the two middle values) |
| `federated_trimmed_mean_1` / `_2` | Drop the 1 / 2 highest and lowest values, average the rest |
| `federated_min_max` | Only for normalization: global min and max over all clients' `sub`/`div` |

- **`s_resampling(models, s)`** — defense from arXiv 2006.09365: builds as many new models as clients, each the average of
  `s` randomly chosen clients (each client used at most `s` times). The aggregation function is then applied to these.
- **`model_update_scaling(global, malicious_models, factor)`** — *update amplification*: malicious model =
  global + factor × (malicious − global). With factor 1 it changes nothing.
- **`model_canceling_attack(global, malicious_models, n_honest)`** — each malicious client sends global × (−honest/malicious),
  so that a plain average of all clients comes out close to zero. Only the inner network is changed, not normalization.
- **`select_mimicked_client(params)`** / **`mimic_attack(models, malicious, mimicked)`** — all malicious clients send an
  exact copy of one randomly chosen honest client's model (giving that client's data extra weight).
- **`init_federated_models(train_dls, params, architecture)`** — creates the global model, one copy per client, computes
  each client's normalization values, combines them (`federated_min_max` → the global range covers all clients), and
  hands identical copies of the global model to every client.
- **`model_poisoning(global, models, params, mimicked_client_id)`** — applies the configured model attack (cancel or
  mimic), then the update scaling, to the malicious clients' models.
- **`model_aggregation(global, models, params)`** — optional s-resampling, then `params.aggregation_function`, then
  returns fresh copies of the new global model for every client.

---

## 12. `supervised_experiments.py` — complete classifier experiments

- **`local_classifier_train_val(train, val, params)`** — used by the grid search: one model, one client, one fold.
  Builds loaders, normalization, trains, returns the validation result.
- **`local_classifiers_train_test(train, local_test, new_test, params)`** — test mode without federation: each client
  trains its own model; all are tested on their own device and on the new device(s). Returns two summed results.
- **`federated_testing(global_model, …, local_results, new_devices_results)`** — tests the global model on the honest
  clients' own test data (summed) and on the new device(s); appends both results to the lists (one entry per round).
- **`fedavg_classifiers_train_test(...)`** — *multi-epoch aggregation*:
  1. loaders (with label flipping for malicious clients), `init_federated_models`, choose a mimicked client if needed;
  2. for each of `federation_rounds` rounds: every client trains `epochs` local epochs with lr × `gamma_round`^round →
     `model_poisoning` → `model_aggregation` → `federated_testing`.
  Returns the per-round results.
- **`fedsgd_classifiers_train_test(...)`** — *mini-batch aggregation*: for each epoch, compute the lr factor by hand
  (same schedule as `StepLR`), run `train_classifiers_fedsgd`, then `federated_testing`.

## 13. `unsupervised_experiments.py` — complete autoencoder experiments

Same structure as section 12, with thresholds added:
- **`local_autoencoder_train_val`** — grid search unit; returns the average **validation loss** (a number, lower is
  better), not a classification result, since validation data is benign only.
- **`local_autoencoders_train_test`** — train each client's autoencoder, compute each client's threshold, test locally and
  on the new device(s); also returns the thresholds.
- **`federated_thresholds(models, threshold_dls, global_threshold, params, global_thresholds)`** — every client computes a
  threshold for the (current global) model on its own benign data; these are aggregated with the same aggregation
  function into `global_threshold`.
- **`federated_testing`** — tests global model + global threshold on honest clients and new device(s).
- **`fedavg_autoencoders_train_test`** — each round: local training → poisoning → aggregation → thresholds → testing.
- **`fedsgd_autoencoders_train_test`** — each epoch: `train_autoencoders_fedsgd`; thresholds and testing only every 10th
  epoch (testing is expensive).

---

## 14. `grid_search.py` — choosing hyper-parameters

- **`get_all_clients_devices(configurations)`** — the distinct clients across all configurations (e.g. 9 one-device
  clients, even though they appear in 9 configurations), so each is evaluated only once.
- **`compute_cv_result(train_val, experiment, params, n_splits)`** — runs the train/validate unit on every fold and sums
  the results.
- **`compute_single_split_result(...)`** — the same with one split of size `val_part` (when `n_splits` is 1).
- **`run_grid_search(all_data, setup, experiment, splitting_function, constant_params, varying_params, configurations, collaborative)`**:
  1. all combinations of `varying_params` (`itertools.product`; e.g. 3 weight decays × 4 layer layouts = 12);
  2. for each distinct client and each combination: cross-validated result;
  3. collaborative: results summed per configuration (all clients of the configuration together); otherwise kept per client;
  4. saved to `grid_search_results/<setup>_<experiment>/run_N/`.

  Only training data is ever used here; the test part is discarded.

## 15. `test_hparams.py` — final test runs

- **`select_experiment_function(experiment, federated)`** — picks one of the six `*_train_test` functions.
- **`compute_rerun_results(...)`** — repeats the experiment `n_random_reruns` times. For federated runs it first picks
  `n_malicious` random clients as malicious (different in each re-run).
- **`test_hyperparameters(all_data, setup, experiment, federated, splitting_function, constant_params, configurations_params, configurations)`** —
  for each configuration: get and split its data, merge its hyper-parameters into `params`, run the re-runs; then save
  everything to `test_results/<setup>_<experiment>[_<federated>]/run_N/`.

---

## 16. `metrics.py` — `BinaryClassificationResult`

Holds four counts: **TP** (attack correctly flagged), **TN** (benign correctly passed), **FP** (benign wrongly
flagged), **FN** (attack missed). "Positive" means attack.
- `update(pred, label)` adds the counts of one batch; `+` adds two results (used to sum clients, folds, attack types).
- Metrics: `tpr` (= recall, sensitivity: share of attacks caught), `tnr` (specificity), `fpr`, `fnr`, `acc`, `precision`,
  `f1`, and `balanced_acc(benign_prop)` (accuracy as if the data had that share of benign). The `minority=True` option of
  recall/precision/F1 computes them for whichever class is smaller.
- `to_json()` — the four counts, which is what the result files store; every metric can be recomputed from them.

## 17. `print_util.py` and `saving.py`

- **`print_util.py`** — functions that print aligned tables through context-printer (`Ctp`): section headers for rounds and
  epochs, the training progress row for classifiers (overwritten in place), loss statistics (min, 1 %, mean, 99 %, max,
  std) for autoencoders, and `print_rates` (TPR, TNR, accuracy, precision, F1, and the four counts).
  `Ctp.enter_section` / `exit_section` create the nesting that `--verbose-depth` cuts off.
- **`saving.py`**:
  - `create_new_numbered_dir(base)` — first free `run_0/`, `run_1/`, … folder;
  - `save_results_gs` — `local_results.json`, `constant_params.json`;
  - `save_results_test` — `local_results.json`, `new_devices_results.json`, `constant_params.json`,
    `configurations_params.json`, and `thresholds.json` for autoencoders;
  - `dumper` — tells `json` how to write results (`to_json`), classes and functions (their name, e.g.
    `"federated_averaging"`).

---

## 18. Outside `src/`

### Result files

Keys are the configuration written out as text, e.g. `"{'clients_devices': [[1], …, [8]], 'test_devices': [0]}"`.

| Folder | Content of `local_results.json` |
|---|---|
| `grid_search_results/…` | for each configuration (or client) → for each hyper-parameter combination → counts summed over folds (autoencoder: a loss) |
| `test_results/…` non-federated | for each configuration → a list of 5 results (one per re-run) |
| `test_results/…_fedavg`, `…_fedsgd` | for each configuration → 5 re-runs → one result **per round / epoch** |

`new_devices_results.json` has the same shape for the unseen device. The committed folders were renamed by hand after
the runs; the names appear to encode the settings: `0,0787` / `0,5` / `0,95` = `benign_prop`, `5cv` = 5-fold
cross-validation, `5rr` = 5 random re-runs, `0,95quantile` / `mean+std` = threshold method. Under
`decentralized_classifier_fedsgd/` the subfolders `NO_ATTACK`, `LABEL_FLIPPING`, `CANCEL`, `MIMIC`, `GRADIENT_FACTOR` are
the attack experiments.

### Notebooks (run from the repository root; they import from `src/`)

| Notebook | Purpose |
|---|---|
| `Exploration.ipynb` | Counts samples of each class per device |
| `Correlations.ipynb` | Feature–label correlations, PCA, and the autocorrelation analysis that motivates the ordered split with a gap (plots in `autocorrelations_all.pdf`) |
| `GS Results.ipynb` | Reads a grid search result and prints the best hyper-parameters per configuration, ready to paste into `configurations_params` in `main.py` |
| `Test results.ipynb` | Tables and plots of the test results (non-federated, thresholds, federated, attacks) |
| `ReLU and ELU.ipynb` | Plots of the two activation functions |
| `Plot_results.ipynb` | Empty |

### PyCharm run configurations (`.idea/runConfigurations/`)

One per experiment the author ran, all running `src/main.py` from the project root, e.g. `fedavg_classifiers_test` =
`decentralized classifier --test --fedavg --collaborative --verbose-depth=2`. The full list: centralized / collaborative /
local grid searches for both approaches, and `single_*` (centralized), `local_*`, `fedavg_*`, `fedsgd_*` tests.

---

## 19. One experiment, end to end

`python src/main.py decentralized classifier --test --fedavg --collaborative`:

1. `main` builds `constant_params` (common + classifier + poisoning + federation with 30 rounds) and the 9
   `decentralized_configurations`; `read_all_data()` loads all CSVs.
2. `test_hyperparameters` → for configuration 1 (clients = devices 1–8, new device = 0): `get_configuration_data`,
   `get_initial_splitting` (79 % / 1 % / 20 % per array), `params` gets this configuration's best `hidden_layers` and lr.
3. `compute_rerun_results` → 5 re-runs; with `n_malicious: 0` no client is malicious.
4. `fedavg_classifiers_train_test`:
   - `prepare_dataloaders`: each client gets 79 000 resampled training rows (≈ 6 200 benign), 20 000 test rows;
     the new device gets 20 000 test rows;
   - `init_federated_models`: global `NormalizingModel(BinaryClassifier)` with the min-max range of all clients, 8 copies;
   - 30 rounds of: 8 × `train_classifier` (4 epochs) → `model_poisoning` (no-op) → `federated_averaging` →
     `federated_testing` (global model on the 8 clients' test data and on device 0).
5. After all 9 configurations: `save_results_test` writes `test_results/decentralized_classifier_fedavg/run_0/`.
6. `Test results.ipynb` reads these files to make the tables and plots.

---

## 20. Where to change things

| To change… | Edit |
|---|---|
| Number of rounds, re-runs, epochs, sample counts (to make runs shorter) | `federation_rounds`, `n_random_reruns`, `epochs`, `samples_per_device` in `main.py` |
| Share of benign data | `benign_prop` in `common_params` |
| Aggregation method / robust defense | `aggregation_function` and `resampling` in `federation_params` |
| Attacks | `poisoning_params` in `main.py` |
| Hyper-parameters tried / used | `varying_params` / `configurations_params` in `main.py` |
| Threshold method | `quantile` in `autoencoder_params` (`None` = mean + std) |
| Network shape | `architectures.py` (layer sizes come from `hidden_layers`) |
| A new aggregation function | add it to `federated_util.py` with the signature `(global_model, models)` |
| Dataset location | `data_path` in `data.py` |

## 21. Things worth knowing

- **Run from the repository root.** Data and results paths are relative (`data/N-BaIoT/`, `test_results/…`).
- **Full runs take hours**: 9 configurations × 5 re-runs × 30 rounds × 8 clients. Reduce the numbers in section 20 for a try-out.
- **Attacks are only enabled by editing `main.py`** (`n_malicious` is 0). If you set `data_poisoning`, you must also set
  `p_poison` (e.g. 1.0), otherwise `get_target_tensor` raises a `ValueError`.
- **`benign_prop: None` does not work for classifiers**, although the comment in `main.py` offers it:
  `get_dataset` computes `attack_samples_per_device // 10` before checking whether resampling is on
  (`supervised_data.py:45`), which fails on `None`.
- The comment on `normalization` in `main.py` spells the option `"0-mean 1var"`; `ml.py` expects `'0-mean 1-var'`.
- The `gan_test` run configuration is left over from an earlier version: there is no `gan` experiment and no
  `--no-federated` flag any more, so it fails.
- **Results are not exactly reproducible**: only `resample_array` fixes a seed. Model initialization, shuffling and the
  choice of malicious clients differ between runs (that is the point of the 5 re-runs).
- **Malicious clients' own test data is excluded** when the global model is evaluated on the clients' devices.
- Thresholds of malicious clients are aggregated like everyone else's; the attacks do not target thresholds.
- `sub`/`div` (normalization) are parameters of the model, so they also pass through aggregation and attacks. This is
  harmless: they are identical on all clients and have zero "update"; the cancel attack explicitly leaves them alone.
- In fedsgd, `zip(*dls)` stops at the shortest loader; it works because resampling gives every client the same number of rows.
- The demo in `demo/` reuses these functions unchanged (`read_device_data`, `prepare_dataloaders`, `init_federated_models`,
  `model_poisoning`, `model_aggregation`, `test_classifier`, …) with much smaller settings; see `demo/CODE_GUIDE.md`, section 2.
