import os, random, time, json
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def set_seed(seed: int, deterministic: bool = True):
    """Fix every random generator so that a run can be repeated exactly."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def classification_metrics(y_true, y_pred, labels=None):
    return {"accuracy": 100 * accuracy_score(y_true, y_pred),
            "macro_f1": 100 * f1_score(y_true, y_pred, average="macro", labels=labels),
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def file_size_mb(path):
    return os.path.getsize(path) / 2 ** 20


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


class Timer:
    def __enter__(self):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0
