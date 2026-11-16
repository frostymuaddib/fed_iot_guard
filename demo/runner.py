"""
Federated learning demo runner.

Runs a real (but scaled-down) federated training of malware-detection classifiers on N-BaIoT, reusing the project's own
code (data splitting, dataloaders, models, poisoning attacks, aggregation functions), and emits an event at every step so
that the web UI can animate what is happening.
"""
import os
import sys
import threading
import time
from copy import deepcopy
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from context_printer import ContextPrinter as Ctp  # noqa: E402

from architectures import BinaryClassifier  # noqa: E402
from data import all_devices, read_device_data, get_configuration_data, get_initial_splitting  # noqa: E402
from federated_util import (init_federated_models, model_poisoning, model_aggregation, federated_averaging,  # noqa: E402
                            federated_median, federated_trimmed_mean_1, federated_trimmed_mean_2)
from metrics import BinaryClassificationResult  # noqa: E402
from supervised_data import get_client_supervised_initial_splitting, prepare_dataloaders  # noqa: E402
from supervised_ml import test_classifier  # noqa: E402

CACHE_PATH = os.path.join(ROOT, 'data', 'demo_cache.npz')
MAX_ROWS_ATTACK = 4000   # rows kept per attack file in the demo cache
MAX_ROWS_BENIGN = 12000  # rows kept per benign file in the demo cache

AGGREGATIONS = {'mean': federated_averaging,
                'median': federated_median,
                'trimmed1': federated_trimmed_mean_1,
                'trimmed2': federated_trimmed_mean_2}


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------

def _subsample(arr: np.ndarray, n: int) -> np.ndarray:
    # Evenly spaced rows: keeps the temporal order, so the project's train/test split (first part / last part) still makes sense
    if len(arr) <= n:
        return arr.astype(np.float32)
    idx = np.linspace(0, len(arr) - 1, n).astype(int)
    return arr[idx].astype(np.float32)


def load_demo_data(log: Callable[[str], None]) -> List[Dict[str, np.ndarray]]:
    """Returns the data in the project's format (one dict per device). Builds a small cache on first use."""
    if os.path.exists(CACHE_PATH):
        log('Loading cached demo data')
        z = np.load(CACHE_PATH)
        data = [{} for _ in all_devices]
        for full_key in z.files:
            device_id, key = full_key.split('|', 1)
            data[int(device_id)][key] = z[full_key]
        return data

    old_cwd = os.getcwd()
    os.chdir(ROOT)  # data.py uses a path relative to the project root
    try:
        data, flat = [], {}
        for device_id in range(len(all_devices)):
            log('Reading {} ({}/{})'.format(all_devices[device_id], device_id + 1, len(all_devices)))
            device_data = read_device_data(device_id)
            small = {key: _subsample(arr, MAX_ROWS_BENIGN if key == 'benign' else MAX_ROWS_ATTACK) for key, arr in device_data.items()}
            data.append(small)
            flat.update({'{}|{}'.format(device_id, key): arr for key, arr in small.items()})
    finally:
        os.chdir(old_cwd)
    np.savez(CACHE_PATH, **flat)
    log('Demo cache written to ' + CACHE_PATH)
    return data


# ----------------------------------------------------------------------------------------------------------------------
# Run control (pause / stop / speed)
# ----------------------------------------------------------------------------------------------------------------------

class StopRun(Exception):
    pass


class Control:
    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self._running = threading.Event()
        self._running.set()
        self.stopped = False

    def pause(self):
        self._running.clear()

    def resume(self):
        self._running.set()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def stop(self):
        self.stopped = True
        self._running.set()

    def checkpoint(self):
        self._running.wait()
        if self.stopped:
            raise StopRun()

    def pace(self, seconds: float) -> None:
        """Sleeps for `seconds` (scaled by the speed), while honoring pause and stop."""
        remaining = seconds / max(self.speed, 0.05)
        while remaining > 0:
            self.checkpoint()
            step = min(0.05, remaining)
            time.sleep(step)
            remaining -= step
        self.checkpoint()

    def ms(self, seconds: float) -> int:
        return int(1000 * seconds / max(self.speed, 0.05))


# Base durations (seconds at speed 1x) of each visual phase
PHASE = {'broadcast': 1.4, 'train': 3.0, 'upload': 1.6, 'aggregate': 1.4, 'evaluate': 1.0}


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------

def metrics(result: BinaryClassificationResult) -> dict:
    return {'acc': result.acc(), 'f1': result.f1(), 'tpr': result.tpr(), 'fpr': result.fpr(),
            'tp': result.tp, 'tn': result.tn, 'fp': result.fp, 'fn': result.fn}


def flat_weights(normalizing_model: nn.Module) -> torch.Tensor:
    return torch.cat([p.flatten() for p in normalizing_model.model.state_dict().values()])


def project_2d(vectors: torch.Tensor, reference: torch.Tensor) -> np.ndarray:
    """PCA of the update vectors, fitted on the `reference` rows (honest clients), applied to all rows."""
    mean = reference.mean(dim=0, keepdim=True)
    centered = reference - mean
    if centered.shape[0] < 2 or torch.allclose(centered, torch.zeros_like(centered)):
        basis = torch.eye(vectors.shape[1])[:, :2]
    else:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        basis = vh[:2].T
        if basis.shape[1] < 2:
            basis = torch.cat([basis, torch.zeros(basis.shape[0], 2 - basis.shape[1])], dim=1)
    return ((vectors - mean) @ basis).numpy()


def build_params(cfg: dict) -> SimpleNamespace:
    test_device = int(cfg['test_device'])
    attack = cfg['attack'] if cfg['n_malicious'] > 0 else 'none'
    params = {
        # Same structure and names as in src/main.py, scaled down for a demo
        'n_features': 115, 'normalization': 'min-max', 'test_bs': 4096,
        'p_test': 0.2, 'p_unused': 0.01, 'p_train_val': 0.79,
        'benign_prop': 0.5,  # balanced data: accuracy is easy to read (50% = random guessing)
        'samples_per_device': int(cfg.get('samples_per_device', 10_000)),
        'cuda': False,
        'activation_fn': torch.nn.ELU, 'hidden_layers': [115, 58],
        'train_bs': 64, 'optimizer': torch.optim.SGD,
        # lr lower than the paper's 0.5 so that the learning curve rises over a few rounds instead of jumping in the first one
        # Both can be chosen in the UI ("Стопа учења", "Локалне епохе по рунди"); clamped to the ranges the UI offers
        'optimizer_params': {'lr': min(max(float(cfg.get('lr', 0.01)), 0.001), 0.5), 'weight_decay': 0.0},
        'epochs': min(max(int(cfg.get('local_epochs', 1)), 1), 5),
        'federation_rounds': int(cfg['rounds']), 'gamma_round': 0.75,
        'aggregation_function': AGGREGATIONS[cfg['aggregation']], 'resampling': None,
        'n_malicious': int(cfg['n_malicious']),
        'data_poisoning': 'all_labels_flipping' if attack == 'label_flip' else None,
        'p_poison': 1.0 if attack == 'label_flip' else None,
        'model_update_factor': float(cfg.get('update_factor', 1.0)) if attack != 'none' else 1.0,
        'model_poisoning': 'cancel_attack' if attack == 'cancel' else None,
        'clients_devices': [[i] for i in range(len(all_devices)) if i != test_device],
        'test_devices': [test_device],
    }
    rng = np.random.RandomState(int(cfg.get('seed', 42)))
    n_clients = len(params['clients_devices'])
    params['malicious_clients'] = set(int(i) for i in rng.choice(n_clients, params['n_malicious'], replace=False))
    return SimpleNamespace(**params)


# ----------------------------------------------------------------------------------------------------------------------
# The federated run
# ----------------------------------------------------------------------------------------------------------------------

def run_federation(all_data: List[Dict[str, np.ndarray]], cfg: dict, emit: Callable[..., None], control: Control,
                   model_holder: Optional[dict] = None) -> None:
    """model_holder (optional): receives a copy of the global model after every evaluation, for the "try the model" step."""
    Ctp.deactivate()
    seed = int(cfg.get('seed', 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    params = build_params(cfg)
    n_clients = len(params.clients_devices)

    # Data: the same splitting as the project's test experiments (train/val part vs. test part of each device)
    clients_data, test_devices_data = get_configuration_data(all_data, params.clients_devices, params.test_devices)
    clients_train, clients_test = get_initial_splitting(get_client_supervised_initial_splitting, clients_data,
                                                        p_test=params.p_test, p_unused=params.p_unused)
    train_dls, local_test_dls, new_test_dl = prepare_dataloaders(clients_train, clients_test, test_devices_data, params, federated=True)

    # Models: the server's global model and one copy per client (normalization values aggregated with min-max)
    global_model, models = init_federated_models(train_dls, params, architecture=BinaryClassifier)

    emit('setup',
         clients=[{'id': i, 'device': params.clients_devices[i][0], 'name': all_devices[params.clients_devices[i][0]],
                   'n_train': len(train_dls[i].dataset), 'malicious': i in params.malicious_clients} for i in range(n_clients)],
         test_device=params.test_devices[0], test_device_name=all_devices[params.test_devices[0]],
         n_test_unseen=len(new_test_dl.dataset),
         rounds=params.federation_rounds, aggregation=cfg['aggregation'],
         attack=cfg['attack'] if params.n_malicious > 0 else 'none',
         n_malicious=params.n_malicious, update_factor=params.model_update_factor,
         n_params=int(flat_weights(global_model).numel()))

    honest = [i for i in range(n_clients) if i not in params.malicious_clients]

    def evaluate_global(round_idx: int) -> None:
        per_client = {}
        total = BinaryClassificationResult()
        for i in honest:
            r = test_classifier(global_model, local_test_dls[i])
            per_client[i] = r.acc()
            total += r
        unseen = test_classifier(global_model, new_test_dl)
        if model_holder is not None:
            # A copy, so the "try the model" step can use it while the next round trains the original
            model_holder.update(model=deepcopy(global_model), round=round_idx, device_id=params.test_devices[0],
                                device_data=test_devices_data[0], label=cfg.get('label', ''))
        emit('global_eval', round=round_idx, local=metrics(total), unseen=metrics(unseen), per_client=per_client,
             dur=control.ms(PHASE['evaluate']))
        control.pace(PHASE['evaluate'])

    # Round 0: the untrained model (about 50% accuracy, i.e. random guessing)
    emit('phase', phase='evaluate', round=0)
    evaluate_global(0)

    criterion = nn.BCELoss()
    for federation_round in range(1, params.federation_rounds + 1):
        control.checkpoint()
        emit('round_start', round=federation_round)

        # 1. The server sends the current global model to every client
        emit('phase', phase='broadcast', round=federation_round, dur=control.ms(PHASE['broadcast']))
        control.pace(PHASE['broadcast'])
        global_before = flat_weights(global_model)

        # 2. Local training (as in train_classifier, but interleaved batch by batch so all clients progress together on screen)
        emit('phase', phase='train', round=federation_round, dur=control.ms(PHASE['train']))
        lr = params.optimizer_params['lr'] * (params.gamma_round ** (federation_round - 1))
        optimizers = [params.optimizer(m.parameters(), lr=lr, weight_decay=params.optimizer_params['weight_decay']) for m in models]
        for m in models:
            m.train()
        losses = [0.0] * n_clients
        n_seen = [0] * n_clients
        for epoch in range(params.epochs):
            iters = [iter(dl) for dl in train_dls]
            n_batches = min(len(dl) for dl in train_dls)
            n_ticks = 20
            tick_every = max(1, n_batches // n_ticks)
            for b in range(n_batches):
                for i in range(n_clients):
                    data, label = next(iters[i])
                    output = models[i](data)
                    loss = criterion(output, label)
                    optimizers[i].zero_grad()
                    loss.backward()
                    optimizers[i].step()
                    losses[i] += loss.item() * len(label)
                    n_seen[i] += len(label)
                if (b + 1) % tick_every == 0 or b == n_batches - 1:
                    progress = (epoch + (b + 1) / n_batches) / params.epochs
                    emit('train_progress', round=federation_round, progress=progress,
                         loss=[losses[i] / max(n_seen[i], 1) for i in range(n_clients)])
                    control.pace(PHASE['train'] / (n_ticks * params.epochs))

        # Each client evaluates its freshly trained local model on its own test data (true labels)
        local_acc = [test_classifier(models[i], local_test_dls[i]).acc() for i in range(n_clients)]
        emit('local_done', round=federation_round, local_acc=local_acc,
             loss=[losses[i] / max(n_seen[i], 1) for i in range(n_clients)])

        # 3. Malicious clients tamper with their update (project's model_poisoning), then everyone uploads
        models = model_poisoning(global_model, models, params)
        deltas = torch.stack([flat_weights(m) - global_before for m in models])
        norms = deltas.norm(dim=1).tolist()
        emit('phase', phase='upload', round=federation_round, dur=control.ms(PHASE['upload']), norms=norms)
        control.pace(PHASE['upload'])

        # 4. The server aggregates (project's aggregation functions) and gets the new global model
        emit('phase', phase='aggregate', round=federation_round, dur=control.ms(PHASE['aggregate']))
        global_model, models = model_aggregation(global_model, models, params)
        agg_delta = flat_weights(global_model) - global_before
        honest_mean = deltas[honest].mean(dim=0)
        points = project_2d(torch.cat([deltas, agg_delta[None], honest_mean[None]]), deltas[honest])
        emit('aggregated', round=federation_round, norms=norms, agg_norm=float(agg_delta.norm()),
             points=points[:n_clients].tolist(), agg_point=points[n_clients].tolist(), honest_mean_point=points[n_clients + 1].tolist())
        control.pace(PHASE['aggregate'])

        # 5. Evaluation of the new global model
        emit('phase', phase='evaluate', round=federation_round)
        evaluate_global(federation_round)
        emit('round_end', round=federation_round)

    emit('done')


# ----------------------------------------------------------------------------------------------------------------------
# "Try the model": real records from the unknown device, fed to the current global model
# ----------------------------------------------------------------------------------------------------------------------

def predict_samples(model_holder: dict, n_benign: int = 4, n_attack: int = 4) -> dict:
    """Picks random records of the unknown device (never used for training) and returns the model's verdict on each.

    The unknown device's data is never seen during training, so this shows how the model judges new traffic.
    """
    model = model_holder.get('model')
    if model is None:
        raise RuntimeError('No trained model yet: start a run first')
    device_data = model_holder['device_data']
    rng = np.random.default_rng()

    attack_keys = [k for k in device_data if k != 'benign']
    picks = [('benign', int(i)) for i in rng.choice(len(device_data['benign']), n_benign, replace=False)]
    for key in rng.choice(attack_keys, n_attack, replace=n_attack > len(attack_keys)):  # different attacks when possible
        picks.append((str(key), int(rng.integers(len(device_data[key])))))
    order = rng.permutation(len(picks))  # mix normal and attack records
    picks = [picks[i] for i in order]

    x = torch.tensor(np.stack([device_data[key][i] for key, i in picks])).float()
    with torch.no_grad():
        model.eval()
        scores = model(x).flatten().tolist()
        normalized = model.normalize(x).clamp(0., 1.)  # what the network actually "sees": 115 values scaled to 0-1

    items = []
    for (key, _), score, features in zip(picks, scores, normalized):
        is_attack = key != 'benign'
        items.append({'kind': key, 'attack': is_attack, 'score': float(score),
                      'correct': (score > 0.5) == is_attack,
                      'features': [round(float(v), 3) for v in features]})
    return {'round': model_holder['round'], 'device_id': model_holder['device_id'], 'label': model_holder['label'],
            'items': items}
