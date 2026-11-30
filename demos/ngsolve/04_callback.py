"""Your own shifted solves in NGSolve: NGCallbackResolvent.

NGPencilResolvent (01_dirichlet_square.py) takes two assembled matrices
and factorizes z B - A itself. NGCallbackResolvent leaves the shifted
solves to you: you give it a factory make(z), and it calls make(z)
once per quadrature node z (results are cached). Use it when you want
to control how the shifted problem is built or solved, for instance to
assemble a z-dependent bilinear form directly, choose a preconditioned
iterative solver, or reuse code that already solves the shifted
problem. The core demo 10_custom_resolvent.py shows the general
Resolvent protocol behind this; NGCallbackResolvent adapts a simpler
per-shift object to it.

The object returned by make(z) must provide, for the pencil
A x = lambda B x:

    act(v, out)    overwrite out with (z B - A)^(-1) B v
    adj(v, out)    overwrite out with (z B - A)^(-H) B^H v
                   (used by mode="biorth")
    rayleigh_nsa(ql, qr, qAq=True)
                   return (ql^H A qr, ql^H B qr) as numpy arrays;
                   when called with qAq=None only the second entry is
                   needed (the first may be None)

and optionally residual(lam, yr, yl) for report_residuals=True. The
arguments v, out, ql, qr are NGSpan objects; their vectors are the
NGSolve MultiVector span._mv. Callbacks must leave their inputs
unchanged and keep constrained (Dirichlet) dofs of the output zero.

Here make(z) assembles the shifted form

    s_z(u, v) = z (u, v) - (grad u, grad v)

on the space of 01_dirichlet_square.py, so z B - A is never formed from
separate matrices, and inverts it with a sparse direct solver. The
eigenvalues are those of the Dirichlet Laplacian: 2 pi**2 and the
double 5 pi**2 inside the circle. The run uses mode="biorth", so adj
is exercised as well.

Requires: ngsolve (pip install 'feast-eig[ngsolve]').
Run:      python demos/ngsolve/04_callback.py
"""

import logging
import sys

import ngsolve as ng
import numpy as np
from netgen.geom2d import unit_square

from feast import Contour, feast
from feast.backends.ngsolve import NGCallbackResolvent, NGSpan

logging.basicConfig(level=logging.INFO, format="%(message)s",
                    stream=sys.stdout)

mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.15))
fes = ng.H1(mesh, order=3, dirichlet="left|right|top|bottom", complex=True)
u, v = fes.TnT()
a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()  # A
b = ng.BilinearForm(u * v * ng.dx).Assemble()                     # B


class ShiftedSolve:
    """The shifted solves at one node z, for NGCallbackResolvent."""

    made = 0  # how many shifted problems were set up

    def __init__(self, z):
        ShiftedSolve.made += 1
        s = ng.BilinearForm(z * u * v * ng.dx
                            - ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
        self.inv = s.mat.Inverse(fes.FreeDofs())  # (z B - A)^(-1)

    def act(self, v, out):
        bv = v.new()               # zero span shaped like v
        bv._mv[:] = b.mat * v._mv  # B v
        out._mv[:] = self.inv * bv._mv

    def adj(self, v, out):
        bv = v.new()
        bv._mv[:] = b.mat.H * v._mv  # B^H v
        out._mv[:] = self.inv.H * bv._mv

    def rayleigh_nsa(self, ql, qr, qAq=True):
        work = qr.new()._mv
        work[:] = b.mat * qr._mv
        h_b = ng.InnerProduct(work, ql._mv).NumPy()  # ql^H B qr
        if qAq is None:
            return None, h_b
        work[:] = a.mat * qr._mv
        h_a = ng.InnerProduct(work, ql._mv).NumPy()  # ql^H A qr
        return h_a, h_b


R = NGCallbackResolvent(ShiftedSolve)
C = Contour.circle(center=40.0, radius=35.0, npts=8)

result = feast(R, C, NGSpan.random(fes, 5, seed=1), mode="biorth", seed=1)

lam = np.sort(result.eigenvalues.real)
exact = np.array([2, 5, 5]) * np.pi**2

assert result.converged
assert np.allclose(lam, exact, rtol=2e-3)  # discretization error
assert np.all(np.abs(result.eigenvalues.imag) < 1e-8)
assert ShiftedSolve.made == C.npts  # make(z) once per node, then cached

print("Dirichlet Laplacian through NGCallbackResolvent")
print(f"  computed: {lam}")
print(f"  exact:    {exact}")
print(f"  shifted problems set up: {ShiftedSolve.made} (one per node)")
