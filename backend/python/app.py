"""
AetherBio quantum microservice: VQE / QAOA-inspired energy minimization on a toy Hamiltonian.
POST /quantum  JSON: { "moleculeFeatures": [float, ...] }
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


def _toy_hamiltonian(params: np.ndarray, feats: np.ndarray) -> float:
    x, y = float(params[0]), float(params[1])
    f = float(np.linalg.norm(feats[:3])) + 1e-6
    r2 = x * x + y * y
    return float(-math.exp(-r2 * 0.6 * f) * 7.4 + 0.4 * math.sin(2.4 * x * f) * math.cos(2.1 * y) + 0.05 * r2)


def _vqe_like_trajectory(feats: list[float], steps: int = 120) -> dict[str, Any]:
    rng = random.Random(int(sum(feats) * 1e6) % (2**31))
    p = np.array([1.6 + 0.1 * rng.random(), -1.8 + 0.1 * rng.random()])
    fvec = np.array(feats[:8] + [0.0] * 8)[:8]
    traj: list[dict[str, Any]] = []
    for i in range(steps):
        eps = 0.012
        ex = (_toy_hamiltonian(p + np.array([eps, 0]), fvec) - _toy_hamiltonian(p - np.array([eps, 0]), fvec)) / (2 * eps)
        ey = (_toy_hamiltonian(p + np.array([0, eps]), fvec) - _toy_hamiltonian(p - np.array([0, eps]), fvec)) / (2 * eps)
        step = 0.22 * math.exp(-i * 0.018)
        noise = math.exp(-i * 0.03) * 0.12
        p = p - step * np.array([ex, ey]) + noise * np.array([rng.random() - 0.5, rng.random() - 0.5])
        e = _toy_hamiltonian(p, fvec)
        traj.append({"energy": e, "params": [float(p[0]), float(p[1])]})
    final_e = _toy_hamiltonian(p, fvec)
    return {"energy": final_e, "conformation": [float(p[0]), float(p[1])], "trajectory": traj}


@app.post("/quantum")
def quantum():
    data = request.get_json(silent=True) or {}
    feats = data.get("moleculeFeatures") or [0.5, 0.5, 0.5]
    try:
        from qiskit import __version__ as qv  # noqa: F401

        _ = qv
    except Exception:
        pass
    out = _vqe_like_trajectory([float(x) for x in feats])
    out["source"] = "python"
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
