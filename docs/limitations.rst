Limitations
===========

These limitations remain open in the current development version.

* **Convergence does not enforce residual accuracy.** The convergence
  flag measures stability of successive in-contour eigenvalue sets.
  Applications can impose an additional acceptance criterion by
  evaluating
  ``resolvent.residual(result.eigenvalues, result.right, result.left)``
  and requiring appropriately normalized residuals to meet a chosen
  tolerance. This requires a backend that implements ``residual``;
  residual definitions and scaling depend on the backend. Setting
  ``report_residuals=True`` records diagnostics but does not make
  residuals part of the stopping criterion.
* **Small residuals do not certify completeness.** Even accurate
  returned eigenpairs do not establish that every eigenvalue inside
  the contour was found. Choose a starting span larger than the
  expected eigenvalue count.
  Passing ``count_probes`` (for example 16) to :func:`~feast.driver.feast`
  adds a stochastic completeness check. It estimates the *unexplained
  weight*: the sum of the contour's filter values f(λ) over every
  eigenvalue not returned, where f is about 1 well inside the contour
  and near 0 far outside. A value near 0 is evidence that little filter
  weight remains unexplained; about 1 per eigenvalue suggests missed
  eigenvalues well inside the contour. FEAST warns when the value
  exceeds both 1/4 and three standard errors. The check is statistical,
  so a missed eigenvalue can go undetected (more probes make that less
  likely), and an eigenvalue just outside the contour can also trigger it.
  It is a stochastic trace estimate [Hut1989]_, [DPS2016]_; see
  :mod:`feast.count` for definitions.
* **Rank tolerances require judgment.** Hermitian and right-only modes
  discard filtered directions with singular values at or below
  ``rank_tol`` times the largest; biorthogonal mode applies ``eta_tol``
  to the B-Gram matrix. Directions below the threshold are discarded
  even when they contain desired spectral content. To judge a cut, look
  at the singular values the decision was based on, recorded per
  iteration in ``result.history.basis_singular_values`` or
  ``gram_singular_values``, together with ``retained_ranks``. A clear
  gap at the cut is reassuring; a smooth decay is not.
* **Contour splitting is distance based.** ``simple_multiple_zoom``
  groups eigenvalues closer than ``delta`` and gives each group a radius
  of half the gap to its nearest outside neighbor. A long chain of
  closely spaced values can extend beyond its proposed circle. Check
  that each contour encloses its intended cluster before using it.
