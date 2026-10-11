References
================

.. [AT2011] H. Avron and S. Toledo, "Randomized algorithms for
   estimating the trace of an implicit symmetric positive
   semi-definite matrix," *Journal of the ACM* 58(2), Article 8, 2011.
   `doi:10.1145/1944345.1944349
   <https://doi.org/10.1145/1944345.1944349>`_

   Accuracy of Hutchinson-type trace estimators.

.. [DPS2016] E. Di Napoli, E. Polizzi and Y. Saad, "Efficient
   estimation of eigenvalue counts in an interval," *Numerical Linear
   Algebra with Applications* 23(4):674–692, 2016.
   `doi:10.1002/nla.2048 <https://doi.org/10.1002/nla.2048>`_

   Stochastic trace estimation of FEAST's filters to count eigenvalues,
   the idea of :mod:`feast.count`.

.. [GGO2020] J. Gopalakrishnan, L. Grubišić and J. Ovall, "Spectral
   discretization errors in filtered subspace iteration," *Mathematics
   of Computation* 89(321):203–228, 2020.
   `doi:10.1090/mcom/3483 <https://doi.org/10.1090/mcom/3483>`_

   FEAST as filtered subspace iteration applied to a discretized
   resolvent of a selfadjoint operator: convergence of the iteration
   (Theorem 3.4), eigenspace discretization errors (Theorem 4.1), and
   bounds on the Hausdorff distance between computed and exact
   eigenvalue clusters (Theorem 5.7, Corollary 5.8), the measure used
   in the convergence test of :doc:`algorithm`.

.. [GPV2022] J. Gopalakrishnan, B. Q. Parker and P. VandenBerge,
   "Computing leaky modes of optical fibers using a FEAST algorithm
   for polynomial eigenproblems," *Wave Motion* 108:102826, 2022.
   `doi:10.1016/j.wavemoti.2021.102826
   <https://doi.org/10.1016/j.wavemoti.2021.102826>`_

   The companion linearization and block recurrences used by
   :class:`~feast.backends.numpy_backend.MatrixPolyResolvent` and
   ``NGPolyResolvent`` (Theorem 4 and Algorithm 1 there), and the
   polynomial section of :doc:`algorithm`.

.. [GP2026] J. Gopalakrishnan and G. Pinochet-Soto, "Reliable
   eigenspace error estimation using source error estimators,"
   *Computational Methods in Applied Mathematics*, 2026 (online ahead
   of print).
   `doi:10.1515/cmam-2025-0161
   <https://doi.org/10.1515/cmam-2025-0161>`_

   The eigenspace gap estimator of :mod:`feast.estimator`
   (Theorem 3.10 there), built from error estimators for the source
   problems solved at the contour nodes.

.. [Hut1989] M. F. Hutchinson, "A stochastic estimator of the trace of
   the influence matrix for Laplacian smoothing splines,"
   *Communications in Statistics – Simulation and Computation*
   18(3):1059–1076, 1989.
   `doi:10.1080/03610918908812806
   <https://doi.org/10.1080/03610918908812806>`_

   The stochastic trace estimator behind the completeness check of
   :mod:`feast.count`.

.. [KPT2016] J. Kestyn, E. Polizzi and P. T. P. Tang, "FEAST
   eigensolver for non-Hermitian problems," *SIAM Journal on Scientific
   Computing* 38(5):S772–S799, 2016.
   `doi:10.1137/15M1026572 <https://doi.org/10.1137/15M1026572>`_

   Our scheme of ``mode="biorth"`` (Algorithm B in :doc:`algorithm`),
   including the rank cut and B-biorthonormalization of the filtered
   spans, is motivated by this paper.

.. [MMMW2021] R. A. Meyer, C. Musco, C. Musco and D. P. Woodruff,
   "Hutch++: optimal stochastic trace estimation," *Symposium on
   Simplicity in Algorithms (SOSA)*, SIAM, 2021, pp. 142–155.
   `doi:10.1137/1.9781611976496.16
   <https://doi.org/10.1137/1.9781611976496.16>`_

   Subtracting a known part of the trace before applying Hutchinson's
   estimator, as the control variate of :mod:`feast.count` does.

.. [Pol2009] E. Polizzi, "Density-matrix-based algorithm for solving
   eigenvalue problems," *Physical Review B* 79:115112, 2009.
   `doi:10.1103/PhysRevB.79.115112
   <https://doi.org/10.1103/PhysRevB.79.115112>`_

   The FEAST algorithm.
