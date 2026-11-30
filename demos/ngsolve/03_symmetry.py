"""Symmetry reduction with NGSolve, for a real and a complex Hermitian pencil.

The NGSolve counterpart of the matrix demo 07_symmetry.py, which
explains the two options. In short: on a contour symmetric about the
real axis (a circle with a real center), reduce_sym factorizes only one
node of each conjugate pair:

* reduce_sym="real" for real matrices. With a real starting span,
  NGSpan.random(fes, m, real=True), the span stays real in
  mode="hermitian" and one solve serves both nodes of a pair, so the
  solves are halved too.

* reduce_sym="hermitian" for Hermitian matrices with complex entries.
  The solve at the mirror node conj(z) uses the conjugate transpose of
  the inverse at z, so the inverse type must support .H (the default
  does).

Part 1 is the Dirichlet Laplacian of 01_dirichlet_square.py, whose
matrices are real. Part 2 is the magnetic Laplacian

    -(∇ - i a)·(∇ - i a) u = lambda u,  u = 0 on the boundary,

with a constant vector potential a. Its matrix has complex entries but
is Hermitian. Since u = exp(i a·x) w turns it into the ordinary
Laplacian for w, its eigenvalues are again (l**2 + m**2) pi**2. The
bilinear form is written with an unconjugated test function v, as
NGSolve forms are: (∇u - i a u)·(∇v + i a v) gives the Hermitian
matrix.

Each part runs FEAST without and with reduce_sym and prints the
eigenvalues (2 pi**2 and the double 5 pi**2, up to discretization
error), the largest difference between the two runs, and the number of
factorizations: 8 nodes without the reduction, 4 with it.

Requires: ngsolve (pip install 'feast-eig[ngsolve]').
Run:      python demos/ngsolve/03_symmetry.py
"""

import ngsolve as ng
import numpy as np
from netgen.geom2d import unit_square

from feast import Contour, feast
from feast.backends.ngsolve import NGPencilResolvent, NGSpan

mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.15))
fes = ng.H1(mesh, order=3, dirichlet="left|right|top|bottom", complex=True)
u, v = fes.TnT()
b = ng.BilinearForm(u * v * ng.dx).Assemble()

C = Contour.circle(center=40.0, radius=35.0, npts=8)
exact = np.array([2, 5, 5]) * np.pi**2


def compare(A, reduce_sym, real):
    """Run FEAST without and with reduce_sym; return both eigenvalue sets
    and whether the final eigenvectors of the reduced run are real."""
    runs = [feast(NGPencilResolvent(fes, A, b.mat), C,
                  NGSpan.random(fes, 5, seed=1, real=real),
                  mode="hermitian", seed=1, reduce_sym=r)
            for r in (False, reduce_sym)]
    assert all(run.converged for run in runs)
    lams = [np.sort(run.eigenvalues.real) for run in runs]
    return lams, runs[1].right.is_real()


def report(title, lams):
    plain, reduced = lams
    print(title)
    print(f"  eigenvalues:     {reduced}")
    print(f"  exact:           {exact}")
    print(f"  max difference:  {np.abs(plain - reduced).max():.1e}"
          "  (with vs without reduce_sym)")
    print(f"  factorizations:  {C.npts} without reduce_sym, "
          f"{C.npts // 2} with it")


# Part 1: real matrices, reduce_sym="real", real starting span #######

a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
lams, stays_real = compare(a.mat, "real", real=True)
assert stays_real  # so each conjugate pair cost one solve
assert np.allclose(lams[1], exact, rtol=2e-3)  # discretization error
assert np.allclose(lams[0], lams[1], rtol=1e-10)
report("Part 1: real pencil, reduce_sym=\"real\"", lams)
print("  final eigenvectors real: ", stays_real)

# Part 2: complex Hermitian matrix, reduce_sym="hermitian" ###########

pot = ng.CF((0.8, -0.5))  # constant vector potential a
am = ng.BilinearForm((ng.grad(u) - 1j * pot * u)
                     * (ng.grad(v) + 1j * pot * v) * ng.dx).Assemble()
lams, _ = compare(am.mat, "hermitian", real=False)
assert np.allclose(lams[1], exact, rtol=2e-3)
assert np.allclose(lams[0], lams[1], rtol=1e-10)
print()
report("Part 2: complex Hermitian, reduce_sym=\"hermitian\"", lams)
