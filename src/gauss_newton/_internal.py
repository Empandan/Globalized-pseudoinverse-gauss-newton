from ._types import *

from enum import Enum
from dataclasses import dataclass

import numpy as np
import numpy.linalg as la


__all__ = [
    "GaussNewtonExitStatus", "GaussNewtonIteration", "GaussNewtonResult"
]


type Header = tuple[str, int]


_INT_WIDTH = 6
_FLOAT_WIDTH = 14
_FLOAT_PRECISION = 4


def _format_positional(f: float) -> str:
    if np.isnan(f):
        return "—"
    return np.format_float_positional(
        f,
        precision=_FLOAT_PRECISION,
        unique=False
    )


def _format_scientific(f: float) -> str:
    if np.isnan(f):
        return "—"
    return np.format_float_scientific(
        f,
        precision=_FLOAT_PRECISION,
        unique=False
    )


def _format_int(x: int) -> str:
    return f"{x:{_INT_WIDTH}d}"


def _format_float(x: Array, scientific: bool = False) -> str:
    fmt = _format_scientific if scientific else _format_positional

    return "".join(
        fmt(f).rjust(_FLOAT_WIDTH)
        for f in np.atleast_1d(x)
    )


def _format_header(*args: Header) -> str:
    return "".join(
        f"{name:>{width}}"
        for name, width in args
    )


def _int_head(name: str) -> Header:
    return name, _INT_WIDTH


def _float_head(name: str) -> Header:
    return name, _FLOAT_WIDTH


class GaussNewtonExitStatus(Enum):
    OPTIMALITY_TOLERANCE = (
        0,
        "Optimization completed. "
        "The gradient norm is within the specified optimality tolerance."
    )
    ITERATION_LIMIT = (
        1,
        "Optimization terminated. "
        "The maximum number of iterations has been reached."
    )
    LINE_SEARCH_FAILED = (
        -1,
        "Optimization terminated. "
        "The line search failed to find an acceptable step size."
    )
    RESIDUAL_FAILED = (
        -2,
        "Optimization terminated. "
        "The residual at the current estimate contains non-finite entries."
    )
    JACOBIAN_FAILED = (
        -3,
        "Optimization terminated. "
        "The Jacobian approximation at the current estimate contains "
        "non-finite entries."
    )
    LSTSQ_FAILED = (
        -4,
        "Optimization terminated. "
        "The least-squares solver failed to find a search direction."
    )


@dataclass(eq=False, frozen=True, slots=True)
class GaussNewtonIteration:
    theta: Vec  # parameter θ_k
    delta: Vec  # search direction Δ_k
    alpha: float  # step size α
    r: Vec     # residual at θ_k
    grad: Vec  # gradient of objective at θ_k
    N: int     # evaluations
    N_ls: int

    def __str__(self) -> str:
        return _format_float(self.theta) \
            + _format_float(la.norm(self.r, ord=np.inf), scientific=True) \
            + _format_float(la.norm(self.grad), scientific=True) \
            + _format_int(self.N) \
            + _format_int(self.N_ls) \
            + _format_float(self.alpha) \
            + _format_float(self.delta, scientific=True)


@dataclass(eq=False, frozen=True, slots=True)
class GaussNewtonResult:
    theta: Vec            # minimizer
    evaluations: int      # total number of evaluations
    iterations: int       # total number of iterations
    grad_norm: float # norm of objective at x
    exit_status: GaussNewtonExitStatus
    metrics: tuple[GaussNewtonIteration, ...]

    def __str__(self) -> str:
        header = _format_header(
            _int_head("k"),
            *(_float_head(f"θ_{i + 1}") for i in range(self.theta.size)),
            _float_head("‖r‖_∞"),
            _float_head("‖∇S‖_2"),
            _int_head("N"),
            _int_head("N_LS"),
            _float_head("α"),
            *(_float_head(f"Δ_{i + 1}") for i in range(self.theta.size)),
        )
        rows = (
            f"{_format_int(k)}{metric}"
            for k, metric in enumerate(self.metrics)
        )

        return "\n".join((
            header,
            "-" * len(header),
            *rows,
            "",
            self.exit_status.value[-1],
            "",
            f"Solution: [{", ".join(
                _format_positional(f) for f in np.atleast_1d(self.theta)
            )}]",
            f"Evaluations: {self.evaluations}",
            f"Iterations: {self.iterations}",
            f"Gradient norm: {_format_scientific(self.grad_norm)}"
        ))

    @property
    def exit_code(self) -> int:
        return self.exit_status.value[0]
