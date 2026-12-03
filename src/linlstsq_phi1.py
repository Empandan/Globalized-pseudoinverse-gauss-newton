# This is for the inital guesses! This one gives you some decent-ish ones for phi_1.
import json

import numpy as np
import numpy.linalg as la


with open("data2.json") as f:
    _DATA = json.load(f)

x = np.array(_DATA["t"], dtype=np.float64)
y = np.array(_DATA["y"], dtype=np.float64)

A = np.vstack([x, np.ones_like(x)]).T

m, c = la.lstsq(A, np.log(y))[0]

print(np.exp(c))
print(-m)

r = np.exp(c) * np.exp(m * x) - y

print(la.norm(r, np.inf))
print(la.norm(r, 2))
