"""Symmetry reduction: half the factorizations for real or Hermitian pencils.

If the quadrature nodes are symmetric about the real axis (the circle
and ellipse contours with a real center place them so), the solve at
a node's mirror image conj(z) can reuse the factorization of z B - A:

* real A and B (reduce_sym="real", or True):
  R(conj z) y = conj(R(z) conj(y)), a solve at z with conjugated data;

* Hermitian A and B, complex entries allowed (reduce_sym="hermitian"):
  conj(z) B - A = (z B - A)^H, so the solve at conj(z) is a solve with
  the conjugate transpose of the same factorization.

Here R(z) = (z B - A)^(-1) B. Either way each conjugate pair of nodes
needs one factorization instead of two. The number of solves is
unchanged, except with reduce_sym="real" and a real span, e.g.
NumpySpan.random(n, m, real=True): then conj(y) = y and one solve
serves both nodes. For a real symmetric pencil in mode="hermitian" a
real span stays real, so the solves are halved too; Part 1 uses one.
Both kinds work in every mode. The pencil property is not checked,
so pass the option only when it holds.

The contour requirement is checked, with an error naming the offending
node: every node's conjugate must also be a node (nodes on the real
axis are allowed); the weights are not restricted.

Part 1 of this demo uses the real finite element pencil of
03_generalized_pencil.py.

Part 2 uses a complex Hermitian matrix: the discrete Laplacian on a ring
of n points threaded by a magnetic flux alpha,

    A = 2 I - exp(i alpha) S - exp(-i alpha) S^T,   B = I,

with S the cyclic shift. Its eigenvalues are 2 - 2 cos(2 pi k / n + alpha).
Each part runs FEAST without and with reduce_sym and checks that the
eigenvalues agree. Without the reduction every one of the 16 nodes
needs a sparse factorization; with it only one node of each conjugate
pair does, here the 8 nodes with Im z > 0.

Requires: numpy, scipy.
Run:      python demos/core/07_symmetry.py

"""

import numpy as np
import scipy.sparse as sp

from feast import Contour, feast
from feast.backends.numpy_backend import MatrixResolvent, NumpySpan


def compare(R, C, n, reduce_sym, real=False, **options):
    """Run FEAST without and with reduce_sym; return both eigenvalue sets."""
    runs = [
        feast(R,
              C,
              NumpySpan.random(n, 6, seed=7, real=real),
              seed=7,
              reduce_sym=r,
              **options) for r in (False, reduce_sym)
    ]
    assert all(run.converged for run in runs)
    return [np.sort(run.eigenvalues.real) for run in runs]


def report(title, lam_plain, lam_reduced, C):
    print(title)
    print(f"  eigenvalues:     {lam_plain}")
    print(f"  max difference:  {np.abs(lam_plain - lam_reduced).max():.1e}"
          "  (with vs without reduce_sym)")
    print(f"  factorizations:  {C.npts} without reduce_sym, "
          f"{C.npts // 2} with it")


# Part 1: real pencil, reduce_sym="real" #############################

n = 300
h = 1.0 / (n + 1)
A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) / h
B = sp.diags([1.0, 4.0, 1.0], [-1, 0, 1], shape=(n, n)) * h / 6
theta = np.arange(1, n + 1) * np.pi * h
exact = 6 / h**2 * (1 - np.cos(theta)) / (2 + np.cos(theta))

C = Contour.circle(center=100.0, radius=80.0, npts=16)

lam_plain, lam_reduced = compare(MatrixResolvent(A, B),
                                 C,
                                 n,
                                 "real",
                                 real=True,
                                 mode="hermitian")
assert np.allclose(lam_plain, exact[1:4], rtol=1e-10)
assert np.allclose(lam_reduced, lam_plain, rtol=1e-12)
assert len(C.z[C.z.imag > 0]) == C.npts // 2  # one node of each pair
report("Part 1: real pencil, reduce_sym=\"real\"", lam_plain, lam_reduced, C)

# Part 2: complex Hermitian matrix, reduce_sym="hermitian" ###########

n = 50
alpha = 0.3
S = sp.diags([np.ones(n - 1), [1.0]], [-1, n - 1], shape=(n, n))  # cyclic
A = 2 * sp.identity(n) - np.exp(1j * alpha) * S - np.exp(-1j * alpha) * S.T
k = np.arange(n)
exact = np.sort(2 - 2 * np.cos(2 * np.pi * k / n + alpha))

C = Contour.circle(center=0.025, radius=0.03, npts=16)
lam_plain, lam_reduced = compare(MatrixResolvent(A),
                                 C,
                                 n,
                                 "hermitian",
                                 mode="hermitian")
assert np.allclose(lam_plain, exact[C.within(exact)], atol=1e-12)
assert np.allclose(lam_reduced, lam_plain, atol=1e-12)
print()
report("Part 2: complex Hermitian, reduce_sym=\"hermitian\"", lam_plain,
       lam_reduced, C)
