"""The Resolvent protocol and the SpectralProjectorApprox composition.

A backend supplies a :class:`Resolvent`; a :class:`~feast.contour.Contour`
supplies the quadrature. :class:`SpectralProjectorApprox` applies the
right and left filters::

    Qr = Σₖ wₖ (zₖ B − A)⁻¹ B Yr
    Ql = Σₖ conj(wₖ) (zₖ B − A)⁻ᴴ Bᴴ Yl

The left filter targets generalized left eigenvectors satisfying
Aᴴ y = conj(λ) Bᴴ y. For general B, it is not the Euclidean adjoint
of the right filter: the order of Bᴴ and the inverse matters.

Quadrature nodes are processed serially. Backend methods control vector
storage and shifted solves. The driver constructs its projector internally;
it does not currently accept a custom projector or an MPI scheduler.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .contour import Contour
from .span import Span

__all__ = [
    "Resolvent",
    "SpectralProjectorApprox",
    "SPA",
    "SymmetryReducedProjector",
]


@runtime_checkable
class Resolvent(Protocol):
    """What a discretization must provide to the FEAST machinery."""

    def apply(self, z: complex, x: Span) -> Span:
        """Return (z B − A)⁻¹ B x as a new span."""
        ...

    def apply_adj(self, z: complex, x: Span) -> Span:
        """Return (z B − A)⁻ᴴ Bᴴ x as a new span."""
        ...

    def new_like(self, x: Span) -> Span:
        """Return a zero span with the same shape/storage as x."""
        ...

    def axpy(self, y: Span, a: complex, x: Span) -> None:
        """y += a * x (in-place accumulation over quadrature nodes)."""
        ...

    def rayleigh(self, yl: Span, yr: Span):
        """Return the pair of small matrices
        (ylᴴ A yr, ylᴴ B yr), each of shape (yl.dim, yr.dim),
        in the backend's inner product."""
        ...

    def gram(self, yl: Span, yr: Span) -> np.ndarray:
        """Return only ylᴴ B yr (used for kernel cleaning)."""
        ...

    def residual(self, lam: np.ndarray, yr: Span, yl: Span | None = None):
        """Optional: one residual diagnostic per eigenvalue, in input order.

        The backend must document its norm, normalization, and treatment
        of left residuals when ``yl`` is supplied. The driver records
        these values without further normalization. MatrixResolvent uses
        unnormalized Euclidean coefficient-vector 2-norms.
        """
        ...


class SpectralProjectorApprox:
    """Quadrature sum of backend resolvent applications."""

    def __init__(self, resolvent: Resolvent, contour: Contour):
        self.resolvent = resolvent
        self.contour = contour

    def apply(self, y: Span) -> Span:
        """Return P·y (right application)."""
        out = self.resolvent.new_like(y)
        for z, w in zip(self.contour.z, self.contour.w):
            self.resolvent.axpy(out, w, self.resolvent.apply(z, y))
        return out

    def apply_adj(self, yl: Span) -> Span:
        """Return the filtered generalized left span.

        Sum ``conj(w) * resolvent.apply_adj(z, yl)`` over the nodes.
        This equals the Euclidean adjoint projector action when B is
        identity; the general pencil uses the left filter defined above.
        """
        out = self.resolvent.new_like(yl)
        for z, w in zip(self.contour.z, self.contour.w):
            self.resolvent.axpy(
                out, np.conjugate(w), self.resolvent.apply_adj(z, yl)
            )
        return out


def _asymmetry_message(z: np.ndarray, i: int, gap: np.ndarray,
                       nmatch: int) -> str:
    """Explain why node z[i] admits no symmetry reduction."""
    head = ("Symmetry reduction (reduce_sym) needs quadrature nodes "
            "symmetric about the real axis: the conjugate of every node "
            "must also be a node, to a relative tolerance of 1e-14 of "
            "max|z|. ")
    if nmatch > 1:
        detail = (f"Node z[{i}] = {z[i]:.6g} has {nmatch} nodes at its "
                  "conjugate position; duplicate nodes are not allowed.")
    else:
        k = int(np.argmin(gap))
        detail = (f"Node z[{i}] = {z[i]:.6g} has no partner: the node "
                  f"nearest its conjugate {np.conj(z[i]):.6g} is "
                  f"z[{k}] = {z[k]:.6g}, at relative distance "
                  f"{gap[k]:.2e}.")
    hint = (" Contour.circle and Contour.ellipse have symmetric nodes "
            "only when their center is real; a custom contour must list "
            "its nodes in conjugate pairs (nodes on the real axis are "
            "allowed).")
    return head + detail + hint + " Or run without reduce_sym."


class SymmetryReducedProjector(SpectralProjectorApprox):
    """Projector application with half the factorizations, by symmetry.

    For each conjugate pair of nodes (z, conj z), only z B − A is
    factorized; the solves at conj z are recovered from that
    factorization by one of two identities, selected by ``kind``:

    ``kind="real"``: A and B are real. Then::

        R(conj z) y = conj(R(z) conj(y)),
        R*(conj z) y = conj(R*(z) conj(y)),

    where R(z) = (z B − A)⁻¹ B and R*(z) = (z B − A)⁻ᴴ Bᴴ are the right
    and left resolvents (``apply`` and ``apply_adj``). Spans must
    provide an in-place ``conjugate()`` (NumpySpan and NGSpan do).
    The number of solves is unchanged, except for real spans: if
    ``y.is_real()`` (an optional span method) returns True, conj(y) = y
    and one solve at z serves both nodes, halving the solves as well.

    ``kind="hermitian"``: A = Aᴴ and B = Bᴴ, complex entries allowed.
    Then conj(z) B − A = (z B − A)ᴴ, so::

        R(conj z) = R*(z),    R*(conj z) = R(z):

    the solve at the mirror node is the adjoint solve at z, which
    backends perform with the factorization of z B − A. The number of
    solves is unchanged.

    Both kinds work for right and left application, hence in every
    mode of :func:`~feast.driver.feast`. The pencil meant is the one
    whose resolvent the backend applies: for a polynomial resolvent
    (companion linearization), ``"real"`` needs real coefficients and
    ``"hermitian"`` does not apply, because the companion pencil is not
    Hermitian. Neither pencil property is checked.

    Contour requirements (checked; a ``ValueError`` otherwise): the node
    set is closed under complex conjugation, to a relative tolerance of
    1e-14 of the largest node modulus. Nodes with
    ``|Im z| < 1e-13 max|z|`` count as real: they are their own mirror
    image, are factorized once each as without the reduction, and are
    used with their imaginary part dropped. The
    weights may be arbitrary: every node keeps its own weight, so the
    sum computed is exactly that of
    :class:`SpectralProjectorApprox`, for any symmetric node set, not
    only circles and ellipses. ``Contour.circle`` and
    ``Contour.ellipse`` with a real center qualify; with a non-real
    center they do not. For a custom contour, the user supplies
    symmetric nodes.

    One adjustment at rounding level: if a mirror weight equals the
    conjugate of its partner's weight to a relative 1e-14 (as for the
    circle and ellipse with a real center), it is set to that conjugate
    exactly, and a real node's weight with negligible imaginary part is
    set to its real part. Then, for ``kind="real"``, a real span is
    mapped to an exactly real span (``real_filter`` is True), so real
    iterates stay real and keep the halved solve count.

    Parameters
    ----------
    resolvent : Resolvent
    contour : Contour
        Nodes symmetric about the real axis, as described above.
    kind : {"real", "hermitian"}, optional
        Which symmetry of the pencil to use. Default ``"real"``.

    Attributes
    ----------
    reduced : list of (int, complex, complex or None)
        One entry per factorized node: its index in ``contour.z``, its
        weight, and the weight of its mirror node (None for a real
        node, which is its own mirror).
    real_filter : bool
        True if the weights are conjugate-symmetric, so that with
        ``kind="real"`` real spans are mapped to real spans.
    """

    KINDS = ("real", "hermitian")

    def __init__(self, resolvent: Resolvent, contour: Contour,
                 kind: str = "real"):
        super().__init__(resolvent, contour)
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind!r}")
        self.kind = kind
        z, w = contour.z, contour.w
        zmax = np.max(np.abs(z))
        wtol = 1e-14 * np.max(np.abs(w))
        used: set[int] = set()
        self.real_filter = True
        self.reduced: list[tuple[int, complex, complex | None]] = []
        self._shift: dict[int, complex] = {}  # node used for the solve
        for i in range(len(z)):
            if i in used:
                continue
            if abs(z[i].imag) < 1e-13 * zmax:
                wi = w[i]
                if abs(wi.imag) <= wtol:
                    wi = complex(wi.real)
                else:
                    self.real_filter = False
                self.reduced.append((i, wi, None))
                self._shift[i] = complex(z[i].real)
                used.add(i)
                continue
            gap = np.abs(z[i].conjugate() - z) / zmax
            match = np.where(gap < 1e-14)[0]
            if len(match) != 1:
                raise ValueError(_asymmetry_message(z, i, gap, len(match)))
            j = int(match[0])
            wj = w[j]
            if abs(wj - np.conjugate(w[i])) <= wtol:
                wj = np.conjugate(w[i])
            else:
                self.real_filter = False
            self.reduced.append((i, w[i], wj))
            self._shift[i] = complex(z[i])
            used.update((i, j))

    @staticmethod
    def _is_real(y: Span) -> bool:
        is_real = getattr(y, "is_real", None)
        return bool(is_real is not None and is_real())

    def _sum(self, y: Span, solve, other, conj_weights: bool) -> Span:
        r = self.resolvent
        real_input = self.kind == "real" and self._is_real(y)
        yc = None
        if self.kind == "real" and not real_input:
            yc = y.copy()
            yc.conjugate()
        out = r.new_like(y)
        for i, w, w_refl in self.reduced:
            z = self._shift[i]
            if conj_weights:
                w = np.conjugate(w)
                w_refl = None if w_refl is None else np.conjugate(w_refl)
            u = solve(z, y)
            if w_refl is None:
                r.axpy(out, w, u)
                continue
            # the solve at conj(z), from the factorization at z
            if self.kind == "hermitian":
                mirror = other(z, y)
            else:
                mirror = (u if real_input else solve(z, yc)).copy()
                mirror.conjugate()
            # add the pair together, so that w u + conj(w) conj(u) has
            # an exactly zero imaginary part when it should
            pair = r.new_like(y)
            r.axpy(pair, w, u)
            r.axpy(pair, w_refl, mirror)
            r.axpy(out, 1.0, pair)
        return out

    def apply(self, y: Span) -> Span:
        """Return P·y, as :meth:`SpectralProjectorApprox.apply`."""
        r = self.resolvent
        return self._sum(y, r.apply, r.apply_adj, conj_weights=False)

    def apply_adj(self, yl: Span) -> Span:
        """Return the filtered left span, as
        :meth:`SpectralProjectorApprox.apply_adj`."""
        r = self.resolvent
        return self._sum(yl, r.apply_adj, r.apply, conj_weights=True)


#: Short alias for :class:`SpectralProjectorApprox`.
SPA = SpectralProjectorApprox
