from ._types import *
from ._internal import *

import numpy as np
import numpy.linalg as la

import matplotlib.pyplot as plt


__all__ = [
    "gauss_newton"
]


def _plot_result(
        phi: Fun2[Vec],
        t: Vec,
        y: Vec,
        x: Vec
    ):
    plt.scatter(t, y, s=30, facecolors="none", edgecolors="black")
    d = np.linspace(np.min(t), np.max(t), 200)
    plt.plot(d, phi(x, d), color="red")
    plt.xlabel(r"$t$")
    plt.ylabel(r"$\varphi(t; \boldsymbol{\theta})$")
    plt.tight_layout()
    plt.show()


def _jacobian_c(
        f: Fun1[Vec],
        x: Array,
        h: float = 1.e-4,
    ) -> Mat:
    x = np.asarray(x, dtype=np.float64, copy=True)

    n, = x.shape
    if n == 0:
        return np.zeros((0, 0))

    def _f(i: int, h: float) -> Vec:
        x_i = x[i]
        x[i] = x_i + h
        y = f(x)
        x[i] = x_i
        return y

    f_h = _f(0, h)
    m, = f_h.shape
    if m == 0:
        return np.zeros((0, n))

    J: Mat = np.empty((m, n))
    J[:, 0] = f_h - _f(0, -h)

    for j in range(1, n):
        J[:, j] = _f(j, h) - _f(j, -h)

    return J / (2. * h)


def _line_search(
        f: Fun0[float],
        d: float,
        epsilon: float = 1e-4,
        maxiter: int = 64
    ) -> float:
    if not np.isfinite(d) or d >= 0.:
        return np.nan
    d = epsilon * d

    f_0 = f(0.)
    if not np.isfinite(f_0):
        return np.nan

    def _armijo(rho: float, f_rho: float) -> bool:
        return np.isfinite(f_rho) and f_rho - f_0 <= rho * d

    alpha = 1.
    f_alpha = f(alpha)

    if _armijo(alpha, f_alpha):
        # Initially try to expand towards larger step sizes
        for _ in range(maxiter):
            beta = alpha * np.sqrt(2)
            f_beta = f(beta)

            # Decreasing and Armijo satisfied?
            if not _armijo(beta, f_beta) or f_beta >= f_alpha:
                break

            alpha, f_alpha = beta, f_beta
    else:
        # Armijo backtracking
        for _ in range(maxiter):
            alpha /= 2.
            if _armijo(alpha, f(alpha)):
                break
        else:
            return np.nan

    return alpha


def gauss_newton(
        phi: Fun2[Vec],
        t: Vec,
        y: Vec,
        theta0: Array,
        grad_tol: float = 1e-4,
        jacobian: Fun1[Mat] | None = None,
        plotout: bool = False,
        printout: bool = False,
        maxiter: int = 100
    ) -> GaussNewtonResult:
    N = N_0 = 0

    def residual(x):
        nonlocal N

        N = N + 1
        return phi(x, t) - y

    def objective(rho):
        r = residual(theta + rho * delta)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.dot(r, r)

    theta = np.asarray(theta0, dtype=np.float64)

    metrics: list[GaussNewtonIteration] = []

    def update_metrics():
        metrics.append(GaussNewtonIteration(
            theta, delta, alpha, r, grad, N - N_0, N_ls
        ))

    i = 0
    while True:
        N_0  = N
        N_ls = 0

        grad = delta = np.full_like(theta, np.nan)
        alpha = grad_norm = np.nan

        r: Vec = residual(theta)
        if not np.isfinite(r).all():
            status = GaussNewtonExitStatus.RESIDUAL_FAILED
            break

        J: Mat = _jacobian_c(residual, theta) \
            if jacobian is None else jacobian(theta)
        grad: Vec = 2 * (J.T @ r)
        if not np.isfinite(J).all() or not np.isfinite(grad).all():
            status = GaussNewtonExitStatus.JACOBIAN_FAILED
            break

        grad_norm = la.norm(grad)
        if grad_norm <= grad_tol:
            status = GaussNewtonExitStatus.OPTIMALITY_TOLERANCE
            break

        if i >= maxiter:
            status = GaussNewtonExitStatus.ITERATION_LIMIT
            break

        try:
            delta = la.lstsq(J, -r)[0]
        except la.LinAlgError:
            pass

        if not np.isfinite(delta).all():
            status = GaussNewtonExitStatus.LSTSQ_FAILED
            break

        N_ls = N
        alpha = _line_search(objective, np.dot(grad, delta))
        N_ls = N - N_ls

        if not np.isfinite(alpha):
            status = GaussNewtonExitStatus.LINE_SEARCH_FAILED
            break

        update_metrics()

        theta = theta + alpha * delta; i = i + 1

    update_metrics()

    if plotout:
        _plot_result(phi, t, y, theta)

    result = GaussNewtonResult(
        theta,
        N,
        i,
        grad_norm,
        status,
        tuple(metrics),
    )

    if printout:
        print(result)

    return result
