"""Inférence NumPy à partir des vrais coefficients exportés par le notebook.
Aucun entraînement, téléchargement, ni exécution de code de modèle à l'inférence.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "modeles"
NAMES = ("MLP", "MLP + attention", "RNN", "RNN + attention", "HMM moyenne", "HMM + attention")
MOTIF = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\d+|[^\W\d_]+|[!?]", re.I)

@dataclass(frozen=True)
class Prediction:
    model: str
    score: float
    weights: np.ndarray
    tokens: tuple
    unknown: int

    @property
    def decision(self):
        return "Frauduleux" if self.score >= .5 else "Légitime"


def normalize(message, length=128):
    words = []
    for match in MOTIF.finditer(str(message)[:30000].lower()):
        m = match[0]
        if m.startswith(("http://", "https://", "www.")):
            m = "lienweb"
        elif "@" in m:
            m = "adressemail"
        elif m.isdigit():
            m = "nombre"
        words.append(m)
        if len(words) == length:
            break
    return tuple(words)


def sigmoid(x):
    x = float(x)
    if x >= 0:
        return float(1 / (1 + np.exp(-x)))
    exp = np.exp(x)
    return float(exp / (1 + exp))


def aggregate(h, coeffs, attention):
    if attention:
        A, b, v = coeffs[-5:-2]
        e = (np.tanh(h @ A + b) @ v).ravel()
        alpha = np.exp(e - e.max())
        alpha /= alpha.sum()
    else:
        alpha = np.full(h.shape[0], 1. / h.shape[0], dtype=np.float32)
    W, b = coeffs[-2:]
    score = sigmoid(((alpha @ h) @ W + b).item())
    if not np.isfinite(score) or not np.isclose(alpha.sum(), 1., atol=1e-6):
        raise ValueError("Sortie du modèle invalide.")
    return score, alpha


def hmm_posteriors(ids, start, trans, emission):
    """Algorithme avant-arrière en échelle normalisée, HMM catégoriel."""
    ids = np.minimum(ids, emission.shape[1] - 1)
    likelihood = emission[:, ids].T
    T, K = likelihood.shape
    fwd = np.empty((T, K), dtype=np.float64)
    scale = np.empty(T, dtype=np.float64)
    fwd[0] = start * likelihood[0]
    scale[0] = fwd[0].sum()
    if scale[0] <= 0:
        raise ValueError("Séquence impossible pour les émissions du HMM.")
    fwd[0] /= scale[0]
    for t in range(1, T):
        fwd[t] = (fwd[t-1] @ trans) * likelihood[t]
        scale[t] = fwd[t].sum()
        if scale[t] <= 0:
            raise ValueError("Séquence impossible pour les émissions du HMM.")
        fwd[t] /= scale[t]
    back = np.ones((T, K), dtype=np.float64)
    for t in range(T-2, -1, -1):
        back[t] = trans @ (likelihood[t+1] * back[t+1]) / scale[t+1]
    posterior = fwd * back
    posterior /= posterior.sum(axis=1, keepdims=True)
    if not np.isfinite(posterior).all():
        raise ValueError("Postérieurs du HMM non finies.")
    return posterior.astype(np.float32)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as blob:
        arrays = [blob[f"arr_{i}"] for i in range(len(blob.files))]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Coefficients non finis : {path.name}")
    return arrays


class Engine:
    def __init__(self, directory=MODEL_DIR):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        self.vocab = self.config["vocab"]
        self.length = int(self.config["longueur"])
        self.seed = int(self.config["graine"])
        if self.length != 128 or float(self.config["seuil"]) != .5:
            raise ValueError("Configuration incompatible avec le protocole de référence.")
        if self.config["variantes"] != list(NAMES[:4]):
            raise ValueError("Ordre des variantes incompatible avec le notebook.")
        self.weights = {}
        for i, name in enumerate(NAMES[:4]):
            path = self.directory / f"modele_{i}.npz"
            if path.is_file():
                self.weights[name] = read_arrays(path)
        self.hmm_base = None
        base = self.directory / "hmm_base_aligne.npz"
        if base.is_file():
            with np.load(base, allow_pickle=False) as blob:
                start, trans, emission = (blob[k].astype(np.float64) for k in ("startprob", "transmat", "emissionprob"))
            if (start.shape != (8,) or trans.shape != (8,8) or emission.shape != (8,256)
                or any(not np.isfinite(a).all() or (a < 0).any() for a in (start, trans, emission))
                or not np.isclose(start.sum(), 1., atol=1e-6)
                or not np.allclose(trans.sum(axis=1), 1., atol=1e-6)
                or not np.allclose(emission.sum(axis=1), 1., atol=1e-6)):
                raise ValueError("Paramètres HMM alignés invalides.")
            self.hmm_base = (start, trans, emission)
            for i, name in enumerate(NAMES[4:]):
                path = self.directory / f"hmm_tete_alignee_{i}.npz"
                if path.is_file():
                    self.weights[name] = read_arrays(path)

    def predict(self, message, models=None):
        tokens = normalize(message, self.length)
        if not tokens:
            raise ValueError("Le message ne contient aucun jeton exploitable.")
        ids = np.array([self.vocab.get(w, 1) for w in tokens], dtype=np.int32)
        unknown = int((ids == 1).sum())
        results = []
        post = None
        for name in (models if models is not None else NAMES):
            if name not in self.weights:
                continue
            coeffs = self.weights[name]
            if name.startswith("HMM"):
                if post is None:
                    post = hmm_posteriors(ids, *self.hmm_base)
                h = post
            else:
                x = coeffs[0][ids]
                if name.startswith("RNN"):
                    W, U, b = coeffs[1:4]
                    prev = np.zeros_like(b)
                    states = []
                    for xt in x:
                        prev = np.tanh((xt @ W + b) + prev @ U)
                        states.append(prev)
                    h = np.stack(states)
                else:
                    W, b = coeffs[1:3]
                    h = np.tanh(x @ W + b)
            score, weights = aggregate(h, coeffs, "attention" in name)
            results.append(Prediction(name, score, weights, tokens, unknown))
        return results


def metrics_from_confusion(tn, fp, fn, tp):
    """Fraude = classe positive. BA indéfinie si une classe est absente."""
    if any(v < 0 for v in (tn, fp, fn, tp)):
        raise ValueError("Comptes négatifs.")
    def divide(a, b):
        return a / b if b else None
    acc = divide(tn+tp, tn+fp+fn+tp)
    recall = divide(tp, tp+fn)
    specificity = divide(tn, tn+fp)
    precision = divide(tp, tp+fp)
    f1 = divide(2*tp, 2*tp+fp+fn)
    ba = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {"Accuracy":acc,"BA":ba,"Rappel":recall,"Spécificité":specificity,"Précision":precision,"F1":f1}
