from collections.abc import Callable

from numpy import ndarray, dtype
from numpy.typing import ArrayLike

import numpy as np


__all__ = [
    "Array", "Vec", "Mat", "Fun0", "Fun1", "Fun2"
]


type Array = ArrayLike

type Vec = ndarray[tuple[int], dtype[np.float64]]
type Mat = ndarray[tuple[int, int], dtype[np.float64]]

type Fun0[R] = Callable[[float], R]
type Fun1[R] = Callable[[Array], R]
type Fun2[R] = Callable[[Array, Array], R]
