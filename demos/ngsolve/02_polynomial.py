"""Quadratic eigenproblem with NGSolve: damped vibrations of a membrane.

Find lambda and u with

    -Δu + c lambda u + lambda**2 u = 0  in the unit square,  u = 0 on
    the boundary,

the NGSolve counterpart of the matrix demo 09_polynomial.py. After
discretization this is (K + lambda C + lambda**2 M) x = 0 with the
stiffness matrix K, the mass matrix M and C = c M. Each Dirichlet
eigenvalue mu of -Δ, namely (l**2 + m**2) pi**2, gives the roots

    lambda = -c/2 ± i sqrt(mu - c**2/4).

The circle below is centered at the + root of mu = 5 pi**2, a double
eigenvalue, so it encloses two eigenvalues (up to discretization
error); the roots of 2 pi**2 and 8 pi**2 lie outside.

Multiply the whole equation by -1 and pass the assembled coefficient
matrices [-K, -C, -M], in increasing powers of lambda, to NGPolyResolvent.
The polynomial used below is P(lambda) = -K - lambda C - lambda**2 M.
This leaves the eigenvalues and physical eigenvectors unchanged and
makes the companion matrix BB = diag(I, M) positive definite on the
free dofs. Positivity gives BB an inner-product interpretation; it is
not required by biorthogonal iteration. The companion matrix AA is
still generally non-Hermitian, so the demo uses mode="biorth".

FEAST runs on the companion linearization, whose vectors live on the
product space R.product_fes with 2 * fes.ndof entries, but only the
fes.ndof-sized matrices P(z) are factorized. Start from R.random_span(m).
R.first(result.right) extracts the right eigenvectors (functions on fes),
R.last(result.left) the left ones.

The printout lists, per eigenvalue, the computed value, its distance
to the exact root of the continuous problem (a discretization error,
not a solver error), and the residual |P(lambda) x| / |x| on the free
dofs (R.residual divided by the coefficient norm of x), which shows the
algebraic accuracy.

Requires: ngsolve (pip install 'feast-eig[ngsolve]').
Run:      python demos/ngsolve/02_polynomial.py
"""

import logging
import sys

import ngsolve as ng
import numpy as np
from netgen.geom2d import unit_square

from feast import Contour, feast
from feast.backends.ngsolve import NGPolyResolvent

logging.basicConfig(level=logging.INFO, format="%(message)s",
                    stream=sys.stdout)

c = 1.0
mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.15))
fes = ng.H1(mesh, order=3, dirichlet="left|right|top|bottom", complex=True)
u, v = fes.TnT()
K = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
C = ng.BilinearForm(c * u * v * ng.dx).Assemble()
M = ng.BilinearForm(u * v * ng.dx).Assemble()

coefs = [(-1.0 * form.mat).CreateSparseMatrix() for form in (K, C, M)]
R = NGPolyResolvent(coefs, fes)
exact = -c / 2 + 1j * np.sqrt(5 * np.pi**2 - c**2 / 4)  # double root
contour = Contour.circle(center=exact, radius=1.5, npts=8)

result = feast(R, contour, R.random_span(4, seed=1), mode="biorth", seed=1)

lam = result.eigenvalues
x = R.first(result.right)  # right eigenvectors on fes
xnorm = np.linalg.norm(x.to_numpy(), axis=0)
residuals = R.residual(lam, result.right) / xnorm  # relative to |x|

assert result.converged
assert len(lam) == 2 and x.dim == 2
assert np.all(np.abs(lam - exact) < 1e-2)  # discretization error
assert np.all(residuals < 1e-6)

print("Quadratic eigenproblem (-K - lambda C - lambda^2 M) x = 0, c = 1")
print(f"  exact root (continuous problem): {exact:.6f}, double")
print("  lambda                 |lambda - exact|  |P(lambda) x|/|x|")
for lk, rk in zip(lam, residuals):
    print(f"  {lk.real:+.6f}{lk.imag:+.6f}j  {abs(lk - exact):16.1e}"
          f"  {rk:17.1e}")
