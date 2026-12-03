# This is for the inital guesses! This one gives you some decent-ish ones for phi_2.
import json

import numpy as np
import numpy.linalg as la


def fit_exponential(x, y):
    A = np.vstack((x, np.ones_like(x))).T
    m, c = la.lstsq(A, np.log(y))[0]
    return np.array((np.exp(c), -m))


def fit_double(x, y, T):
    i = np.searchsorted(x, T, side="left")

    # Estimate the slower exponential component.
    beta1, beta2 = fit_exponential(x[i:], y[i:])

    # Subtract its estimated contribution.
    z = y[:i] - beta1 * np.exp(-beta2 * x[:i])

    # Estimate the faster exponential component.
    mask = z > 0
    beta3, beta4 = fit_exponential(x[:i][mask], z[mask])

    return np.array([beta1, beta2, beta3, beta4])


def print_result(name, params, r):
    print(f"{name} = {params}")
    print(f"‖r‖∞ = {la.norm(r, np.inf):.6f}")
    print(f"‖r‖₂ = {la.norm(r, 2):.6f}")
    print("---")


with open("data2.json") as f:
    _DATA = json.load(f)

x = np.array(_DATA["t"], dtype=np.float64)
y = np.array(_DATA["y"], dtype=np.float64)

for T in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9):
    beta = fit_double(x, y, T)
    r = (
        beta[0] * np.exp(-beta[1] * x)
        + beta[2] * np.exp(-beta[3] * x)
        - y
    )

    print(f"T = {T}")
    print_result("β", beta, r)

#for filename, T in [("data1.json", 0.6),
#                    ("data2.json", 1)]:
#
#    with open(filename) as f:
#        data = json.load(f)
#
#    x = np.array(data["t"], dtype=np.float64)
#    y = np.array(data["y"], dtype=np.float64)
#
#    print(f"--- {filename} ---")
#
#    # Two-phase model.
#    beta = fit_double(x, y, T)
#    r = (
#        beta[0] * np.exp(-beta[1] * x)
#        + beta[2] * np.exp(-beta[3] * x)
#        - y
#    )
#
#    print_result("β⁽⁰⁾", beta, r)
