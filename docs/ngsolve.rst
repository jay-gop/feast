NGSolve usage and API
===========================

A finite element pencil
-----------------------------

Assemble the matrices on a complex finite element space. The resolvent
restricts shifted inverses to the space's free degrees of freedom.

.. code-block:: python

   import ngsolve as ng
   from netgen.geom2d import unit_square
   from feast import Contour, feast
   from feast.backends.ngsolve import NGPencilResolvent, NGSpan
   from feast.backends.ngsolve.post import gridfun

   mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.15))
   fes = ng.H1(
       mesh, order=3, dirichlet="left|right|top|bottom", complex=True,
   )
   u, v = fes.TnT()
   a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
   b = ng.BilinearForm(u * v * ng.dx).Assemble()
   R = NGPencilResolvent(fes, a.mat, b.mat)
   C = Contour.circle(center=20.0, radius=10.0, npts=8)
   Y = NGSpan.random(fes, 3, seed=10)
   result = feast(R, C, Y, mode="biorth", seed=1)
   mode = gridfun(result.right, i=0)
   print(result.eigenvalues)

This contour targets the ground state near ``2π²``. To visualize the
result in an appropriate GUI or notebook environment, use ``ng.Draw(mode)``
or ``feast.backends.ngsolve.post.draw(result.right)``.

Pass ``inverse="umfpack"`` or another available inverse type to the
resolvent to select a solver. Left filtering requires the inverse's
conjugate-transpose operation to work correctly. Symmetry reduction
needs a contour symmetric about the real axis and either real matrices
(``reduce_sym="real"``) or Hermitian ones, complex entries allowed
(``reduce_sym="hermitian"``). The Hermitian variant replaces each
mirror-node solve by a solve with the conjugate transpose of the
inverse at the other node, so it too needs that operation. With real
matrices and a real starting span (``NGSpan.random(fes, m,
real=True)``), ``reduce_sym="real"`` also halves the solves in
``mode="hermitian"``, since the span then stays real. The
:doc:`demos` page shows both variants (NGSolve, Symmetry reduction).

Polynomial eigenproblems
------------------------------

For ``A(λ) = A0 + λ A1 + ... + λᵈ Ad``, pass the assembled coefficient
matrices to ``NGPolyResolvent``. It is the NGSolve counterpart of
:class:`~feast.backends.numpy_backend.MatrixPolyResolvent` and has the
same ``first`` and ``last`` helpers. Both implement the companion
linearization of [GPV2022]_, factorizing only the ``fes.ndof``-sized
matrix ``A(z)`` at each quadrature node. Its initial spans live on
``R.product_fes``, whose vectors have ``d * fes.ndof`` entries.

Continuing from the finite element assembly above:

.. code-block:: python

   from feast.backends.ngsolve import NGPolyResolvent

   negm = ng.BilinearForm(-u * v * ng.dx).Assemble()
   zero = negm.mat.CreateMatrix()
   zero.AsVector().data = 0.0 * negm.mat.AsVector()
   Rpoly = NGPolyResolvent([a.mat, zero, negm.mat], fes)
   Cpoly = Contour.circle(center=4.4, radius=1.5, npts=8)
   result = feast(
       Rpoly, Cpoly, Rpoly.random_span(3, seed=10),
       mode="biorth", seed=1,
   )
   physical_right = Rpoly.first(result.right)
   physical_left = Rpoly.last(result.left)

This solves ``K x = λ² M x`` for the positive ground-state root near
``sqrt(2) * π``. The last block of a left companion eigenvector is a
left null vector of the evaluated polynomial. The companion pencil is
generally non-Hermitian even when its coefficients are Hermitian, so
use ``mode="biorth"`` or ``mode="right"``.

The companion matrix ``BB = diag(I, ..., -Ad)`` defines an inner
product if ``-Ad`` is Hermitian positive definite on the free degrees
of freedom, or a semi-inner product if it is positive semidefinite.
Biorthogonal and right-only iteration do not require this positivity
or Hermitian symmetry of ``Ad``. The shifted polynomial matrices must
be invertible at the quadrature nodes, and the reduced eigenproblem
must remain well posed. A positive definite ``BB`` alone does not make
the companion pencil Hermitian.

The damped-membrane example on the :doc:`demos` page (NGSolve,
Quadratic eigenproblem) solves ``(K + λ C + λ² M) x = 0`` after
multiplying the whole equation by -1. Supplying ``[-K, -C, -M]``
makes ``BB = diag(I, M)`` positive definite without changing the
eigenvalues or physical eigenvectors; the example still uses
``mode="biorth"``.

Your own shifted solves
-----------------------------

``NGCallbackResolvent`` leaves the shifted solves to you. Pass it a
factory ``make(z)``; it calls the factory once per quadrature node and
caches the result. The object returned must provide ``act`` (the solve
with :math:`(zB - A)^{-1}B`), ``adj`` (with :math:`(zB - A)^{-H}B^H`,
for ``mode="biorth"``) and ``rayleigh_nsa`` (the reduced matrices), as
documented on the class. Use it to assemble a shift-dependent form
directly, to use a preconditioned iterative solver, or to reuse
existing solver code. The :doc:`demos` page has a complete example
(NGSolve, Your own shifted solves); for backends outside NGSolve, the
core demo "Writing your own resolvent" implements the
:class:`~feast.projector.Resolvent` protocol directly.

Backend reference
-----------------------

.. automodule:: feast.backends.ngsolve.span
   :members:
   :undoc-members:

.. automodule:: feast.backends.ngsolve.resolvent
   :members:
   :undoc-members:

.. automodule:: feast.backends.ngsolve.poly
   :members:
   :undoc-members:

.. automodule:: feast.backends.ngsolve.post
   :members:
