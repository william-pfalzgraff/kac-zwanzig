# Changelog

## 0.5.0 - 2026-11-29 

- Numerical velocity derivatives for the derivative estimators. `numerical=None | True | f(x, dt)`
  on `System.inversion_data`, the new `VACFEstimate.cdot` and `BootstrapResult.cdot`
  (`True` means `np.gradient` with `edge_order=2`; any function with its calling convention works). The asymmetric
  estimator becomes $D C$; the symmetric one also differentiates the cross-correlations
  $\langle v(t) v(s)\rangle$, which `sampled_vacf` now keeps at a few offsets around each
  time origin (`fd_offsets`, default `-2..2`) and the bootstrap resamples.
- `derivative=` also accepts a callable (shorthand for `"acc"` with that rule).
- With `estimate=None`, `inversion_data` now honours `"fdN"` and `numerical=` (applied to the
  exact `C`); the default is still the exact derivative.
- New helpers `select_derivative`, `partner_derivative`, `default_numerical_derivative`, `DEFAULT_FD_OFFSETS`.

## 0.4.1 — 2026-09-11

Metadata only: the PyPI summary now matches the repository description. No code changes.

## 0.4.0 — 2026-09-10

First public release. Renamed from the internal package `kz` to `kac_zwanzig`
(distribution `kac-zwanzig`); the API is otherwise that of the internal 0.3.0.

- Baths: `ohmic`, `debye` presets with closed-form continuum kernels; `Bath.from_spectral_density`
  for any spectral density; midpoint-uniform and inverse-CDF frequency grids.
- Exact finite-bath quantities: kernel, memory kernel, velocity autocorrelation function and its
  derivatives, from one symmetric eigensolve of the arrowhead Hessian.
- Exact trajectories: velocity, acceleration, position and the random force of the generalized
  Langevin equation, from canonical initial conditions; `gle_residual` verifies the equation on a trajectory.
- Sampled correlation functions from independent trajectories in a collapsed form that never
  stores the trajectories; acceleration-based and finite-difference derivative estimators;
  standard errors from groups of trajectories; a group bootstrap that preserves the time
  correlation of the noise; analytic noise formulas for both normalizations.
- `System.inversion_data` bundles `C`, `dC/dt` and the exact memory kernel for any
  kernel-extraction method.
- Examples: quickstart (script and executed notebook), frequency-grid comparison, sampling-noise
  and derivative study, orientation plots, and a deliberately simple trapezoid inversion.
- Documentation: introductory README with numbered equations, `docs/theory.md`, and the
  frequency-grid notes `docs/frequency_grids.pdf`.
