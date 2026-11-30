"""Writing your own resolvent: a matrix-free periodic Laplacian.

feast() never sees matrices. It talks to a resolvent object through
six methods, the Resolvent protocol (feast.projector.Resolvent), for a
pencil A x = lambda B x and R(z) = (z B - A)^(-1) B:

    apply(z, x)       R(z) x, a new span
    apply_adj(z, x)   (z B - A)^(-H) B^H x, used by mode="biorth"
    new_like(x)       a zero span shaped like x
    axpy(y, a, x)     y += a x, in place
    rayleigh(yl, yr)  the small matrices yl^H A yr and yl^H B yr
    gram(yl, yr)      yl^H B yr alone

plus, optionally, residual(lam, yr, yl) for report_residuals=True.
Any object with these methods works; spans here are NumpySpan.

The example solves without any matrix or factorization. A is the
second difference operator on a periodic grid of n points,

    (A x)_j = 2 x_j - x_(j-1) - x_(j+1)   (indices mod n),   B = I.

A is circulant, so the discrete Fourier transform diagonalizes it with
eigenvalues mu_k = 2 - 2 cos(2 pi k / n). A shifted solve is then a
division in Fourier space: (z - A)^(-1) x = ifft(fft(x) / (z - mu)).
Since A is real symmetric, the adjoint solve is the same with conj(z).

The circle encloses mu_0 = 0 and the double eigenvalues mu_1 = mu_(n-1)
and mu_2 = mu_(n-2), five in all. The demo checks them against the
exact values and checks that the eigenvectors are orthonormal.

Requires: numpy, scipy.
Run:      python demos/core/10_custom_resolvent.py
"""

import logging
import sys

import numpy as np

from feast import Contour, feast
from feast.backends.numpy_backend import NumpySpan

logging.basicConfig(level=logging.INFO, format="%(message)s",
                    stream=sys.stdout)


class PeriodicLaplacian:
    """Resolvent of the periodic second difference operator, via FFT."""

    def __init__(self, n):
        self.mu = 2 - 2 * np.cos(2 * np.pi * np.arange(n) / n)

    def _divide(self, x, d):
        """ifft(fft(x) * d) for each column of the span x."""
        return np.fft.ifft(np.fft.fft(x.data, axis=0) * d[:, None], axis=0)

    def apply(self, z, x):
        return NumpySpan(self._divide(x, 1 / (z - self.mu)))

    def apply_adj(self, z, x):
        return NumpySpan(self._divide(x, 1 / (np.conj(z) - self.mu)))

    def new_like(self, x):
        return NumpySpan(np.zeros_like(x.data, dtype=complex))

    def axpy(self, y, a, x):
        y.data += a * x.data

    def rayleigh(self, yl, yr):
        a_yr = self._divide(yr, self.mu)  # A yr
        return yl.data.conj().T @ a_yr, self.gram(yl, yr)

    def gram(self, yl, yr):
        return yl.data.conj().T @ yr.data  # B = I


n = 64
R = PeriodicLaplacian(n)
C = Contour.circle(center=0.02, radius=0.03, npts=16)

result = feast(R, C, NumpySpan.random(n, 8, seed=2), mode="hermitian",
               seed=2)

lam = np.sort(result.eigenvalues.real)
exact = np.sort(R.mu[C.within(R.mu)])
x = result.right.data

assert result.converged
assert len(exact) == 5
assert np.allclose(lam, exact, atol=1e-12)
assert np.allclose(x.conj().T @ x, np.eye(5), atol=1e-10)

print("Periodic Laplacian through a matrix-free resolvent")
for name, values in (("computed", lam), ("exact", exact)):
    text = np.array2string(values, precision=8, suppress_small=True)
    print(f"  {name + ':':9} {text}")
