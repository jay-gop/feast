import numpy as np
import pytest

from feast import (
    Contour,
    SpectralProjectorApprox,
    SymmetryReducedProjector,
    feast,
)
from feast.backends.numpy_backend import MatrixResolvent, NumpySpan


def real_sym_matrix(n=30, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    return (A + A.T) / 2


def test_reduced_apply_matches_full():
    A = real_sym_matrix()
    exact = np.sort(np.linalg.eigvalsh(A))
    C = Contour.circle(center=exact[0], radius=0.5 * (exact[1] - exact[0]),
                       npts=8)
    y = NumpySpan.random(A.shape[0], 3, seed=1)
    full = SpectralProjectorApprox(MatrixResolvent(A), C).apply(y)
    red = SymmetryReducedProjector(MatrixResolvent(A), C).apply(y)
    assert np.allclose(full.data, red.data, atol=1e-12)


def test_reduced_halves_factorizations():
    A = real_sym_matrix()
    C = Contour.circle(center=0.0, radius=1.0, npts=8)
    R = MatrixResolvent(A)
    SymmetryReducedProjector(R, C).apply(NumpySpan.random(A.shape[0], 2))
    assert len(R._lu) == 4  # 8 nodes, 4 conjugate pairs


def test_feast_reduce_sym_converges():
    A = real_sym_matrix()
    exact = np.sort(np.linalg.eigvalsh(A))
    C = Contour.circle(
        center=0.5 * (exact[0] + exact[2]),
        radius=0.55 * (exact[2] - exact[0]),
        npts=16,
    )
    res = feast(
        MatrixResolvent(A), C, NumpySpan.random(A.shape[0], 6, seed=0),
        mode="hermitian", reduce_sym=True, stop_tol=1e-12,
    )
    assert res.converged
    assert np.allclose(np.sort(res.eigenvalues.real)[:3], exact[:3],
                       atol=1e-8)


def real_pencil(n=30, seed=2):
    """Real, non-symmetric A and real symmetric positive definite B."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    M = rng.standard_normal((n, n))
    return A, M @ M.T / n + np.eye(n)


def hermitian_pencil(n=30, seed=3):
    """Complex Hermitian A and Hermitian positive definite B."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return (A + A.conj().T) / 2, M @ M.conj().T / n + np.eye(n)


def nodes_with_real_axis_points(npts=8):
    """Circle nodes including the two on the real axis (theta = 0, pi)."""
    theta = 2 * np.pi * np.arange(npts) / npts
    z = 0.3 + 1.2 * np.exp(1j * theta)
    w = -1.2 * np.exp(1j * theta) / npts   # trapezoid weights
    return Contour.custom(z, w, lambda lam: np.abs(lam - 0.3) < 1.2)


@pytest.mark.parametrize("kind, pencil",
                         [("real", real_pencil),
                          ("hermitian", hermitian_pencil)])
@pytest.mark.parametrize("contour",
                         [Contour.circle(center=0.3, radius=1.2, npts=8),
                          nodes_with_real_axis_points()])
def test_reduced_apply_and_apply_adj_match_full(kind, pencil, contour):
    A, B = pencil()
    y = NumpySpan.random(A.shape[0], 3, seed=4)
    full = SpectralProjectorApprox(MatrixResolvent(A, B), contour)
    R = MatrixResolvent(A, B)
    red = SymmetryReducedProjector(R, contour, kind=kind)
    assert np.allclose(red.apply(y).data, full.apply(y).data, atol=1e-12)
    assert np.allclose(red.apply_adj(y).data, full.apply_adj(y).data,
                       atol=1e-12)
    assert len(R._lu) == len(red.reduced) < contour.npts


def test_real_kind_is_wrong_for_complex_hermitian():
    A, B = hermitian_pencil()
    C = Contour.circle(center=0.3, radius=1.2, npts=8)
    y = NumpySpan.random(A.shape[0], 2, seed=5)
    full = SpectralProjectorApprox(MatrixResolvent(A, B), C).apply(y)
    red = SymmetryReducedProjector(MatrixResolvent(A, B), C,
                                   kind="real").apply(y)
    assert not np.allclose(red.data, full.data, atol=1e-6)


def _contour_around(lam, k):
    """Circle around the k eigenvalues of lam nearest 0 (real or complex)."""
    lam = lam[np.argsort(np.abs(lam))]
    radius = 0.5 * (np.abs(lam[k - 1]) + np.abs(lam[k]))
    return Contour.circle(center=0.0, radius=radius, npts=16), lam[:k]


@pytest.mark.parametrize("mode", ["hermitian", "right", "biorth"])
def test_feast_hermitian_kind_all_modes(mode):
    A, B = hermitian_pencil()
    C, want = _contour_around(np.linalg.eigvals(np.linalg.solve(B, A)), 3)
    R = MatrixResolvent(A, B)
    res = feast(R, C, NumpySpan.random(A.shape[0], 6, seed=0), mode=mode,
                seed=0, reduce_sym="hermitian", stop_tol=1e-12)
    assert res.converged
    assert np.allclose(np.sort(res.eigenvalues.real), np.sort(want.real),
                       atol=1e-8)
    assert len(R._lu) == C.npts // 2


@pytest.mark.parametrize("mode", ["right", "biorth"])
@pytest.mark.parametrize("reduce_sym", [True, "real"])
def test_feast_real_kind_nonsymmetric(mode, reduce_sym):
    A, B = real_pencil()
    lam = np.linalg.eigvals(np.linalg.solve(B, A))
    C, want = _contour_around(lam, 3)
    R = MatrixResolvent(A, B)
    res = feast(R, C, NumpySpan.random(A.shape[0], 8, seed=0), mode=mode,
                seed=0, reduce_sym=reduce_sym, stop_tol=1e-12)
    assert res.converged
    # every wanted eigenvalue found (conjugate pairs tie in real part)
    assert len(res.eigenvalues) == len(want)
    assert all(np.abs(res.eigenvalues - mu).min() < 1e-8 for mu in want)
    assert len(R._lu) == C.npts // 2


def test_invalid_reduce_sym_rejected():
    with pytest.raises(ValueError, match="reduce_sym"):
        feast(MatrixResolvent(np.eye(2)), Contour.circle(0, 1, npts=4),
              NumpySpan.random(2, 1), reduce_sym="complex")
    with pytest.raises(ValueError, match="kind"):
        SymmetryReducedProjector(MatrixResolvent(np.eye(2)),
                                 Contour.circle(0, 1, npts=4), kind="x")


def test_asymmetric_nodes_rejected():
    z = np.exp(1j * np.linspace(0.1, 2, 5))
    C = Contour.custom(z, np.ones(5), lambda lam: np.abs(lam) < 1)
    with pytest.raises(ValueError, match=r"z\[0\].*no partner"):
        SymmetryReducedProjector(MatrixResolvent(np.eye(3)), C)


@pytest.mark.parametrize("contour, message", [
    (Contour.circle(center=2 + 0.5j, radius=1, npts=8), "center is real"),
    (Contour.custom(np.array([1j, -1j, -1j]), np.ones(3),
                    lambda lam: np.abs(lam) < 1), "duplicate"),
])
def test_inadmissible_contour_message(contour, message):
    """feast fails before any solve, saying which node and why."""
    R = CountingResolvent(np.diag(np.arange(1.0, 20.0)))
    with pytest.raises(ValueError, match=message) as info:
        feast(R, contour, NumpySpan.random(19, 2, seed=0), reduce_sym=True)
    assert "reduce_sym" in str(info.value)
    assert R.solves == 0


def test_conjugate_inplace():
    s = NumpySpan.random(5, 2, seed=0)
    ref = s.data.copy()
    s.conjugate()
    assert np.array_equal(s.data, ref.conj())


class CountingResolvent(MatrixResolvent):
    """MatrixResolvent that counts right-hand sides solved."""

    def __init__(self, A, B=None):
        super().__init__(A, B)
        self.solves = 0

    def apply(self, z, x):
        self.solves += x.dim
        return super().apply(z, x)


def test_random_real_span():
    assert NumpySpan.random(5, 2, seed=0, real=True).is_real()
    assert not NumpySpan.random(5, 2, seed=0).is_real()
    # the real option does not change the default stream
    a = NumpySpan.random(5, 2, seed=0).data
    b = NumpySpan.random(5, 2, seed=0, real=True).data
    assert np.array_equal(a.real, b.real)


@pytest.mark.parametrize("contour",
                         [Contour.circle(center=0.3, radius=1.2, npts=8),
                          nodes_with_real_axis_points()])
def test_real_span_one_solve_per_pair(contour):
    A, B = real_pencil()
    y = NumpySpan.random(A.shape[0], 3, seed=4, real=True)
    full = SpectralProjectorApprox(MatrixResolvent(A, B), contour).apply(y)
    R = CountingResolvent(A, B)
    red = SymmetryReducedProjector(R, contour, kind="real")
    assert red.real_filter
    out = red.apply(y)
    assert R.solves == 3 * len(red.reduced)  # one solve per pair
    assert np.allclose(out.data, full.data, atol=1e-12)
    assert out.is_real()  # exactly real, not just to rounding


def test_asymmetric_weights_still_correct():
    z = Contour.circle(center=0.3, radius=1.2, npts=8).z
    w = np.random.default_rng(1).standard_normal(8) + 0j  # not conj pairs
    C = Contour.custom(z, w, lambda lam: np.abs(lam - 0.3) < 1.2)
    A, B = real_pencil()
    y = NumpySpan.random(A.shape[0], 2, seed=4, real=True)
    red = SymmetryReducedProjector(MatrixResolvent(A, B), C, kind="real")
    assert not red.real_filter
    full = SpectralProjectorApprox(MatrixResolvent(A, B), C).apply(y)
    assert np.allclose(red.apply(y).data, full.data, atol=1e-12)


def test_feast_real_span_halves_solves():
    A = real_sym_matrix()
    exact = np.sort(np.linalg.eigvalsh(A))
    C = Contour.circle(center=0.5 * (exact[0] + exact[2]),
                       radius=0.55 * (exact[2] - exact[0]), npts=16)
    runs = {}
    for real in (False, True):
        R = CountingResolvent(A)
        res = feast(R, C, NumpySpan.random(A.shape[0], 6, seed=0, real=real),
                    mode="hermitian", seed=0, reduce_sym="real",
                    stop_tol=1e-12)
        assert res.converged
        assert np.allclose(np.sort(res.eigenvalues), exact[:3], atol=1e-8)
        runs[real] = (R.solves, res.iterations, res.right.is_real())
    s_cplx, it_cplx, _ = runs[False]
    s_real, it_real, stays_real = runs[True]
    assert stays_real
    assert s_real / it_real == s_cplx / it_cplx / 2
