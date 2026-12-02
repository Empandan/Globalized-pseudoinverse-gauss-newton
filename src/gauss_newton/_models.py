from ._types import *

from typing import Literal

import json

import numpy as np


__all__ = [
    "get_model"
]


def _phi0(x: Array, t: Array) -> Vec:
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    return x[0] + x[1] * t


def _jac0(_: Array, t: Array) -> Mat:
    t = np.asarray(t, dtype=np.float64)

    return np.column_stack((
        np.ones_like(t),
        t
    ))


def _phi1(x: Array, t: Array) -> Vec:
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    return x[0] * np.exp(-x[1] * t)


def _jac1(x: Array, t: Array) -> Mat:
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    a = np.exp(-x[1] * t)

    return np.column_stack((
        a,
        -x[0] * t * a
    ))


def _phi2(x: Array, t: Array) -> Vec:
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    return x[0] * np.exp(-x[1] * t) + x[2] * np.exp(-x[3] * t)


def _jac2(x: Array, t: Array) -> Mat:
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    a = np.exp(-x[1] * t)
    b = np.exp(-x[3] * t)

    return np.column_stack((
        a,
        -x[0] * t * a,
        b,
        -x[2] * t * b
    ))


_MODELS = {
    "phi0": (_phi0, _jac0),
    "phi1": (_phi1, _jac1),
    "phi2": (_phi2, _jac2),
}


def get_model(
        model: Literal["phi0", "phi1", "phi2"] = "phi0",
        dataset: Literal["data1", "data2"] = "data1"
    ) -> tuple[Vec, Vec, Fun2[Vec], Fun1[Mat]]:
    phi, jacobian = _MODELS[model]

    with open(f"{dataset}.json") as f:
        data = json.load(f)

    t: Vec = np.asarray(data["t"], dtype=np.float64)
    y: Vec = np.asarray(data["y"], dtype=np.float64)

    return t, y, phi, lambda x: jacobian(x, t)
