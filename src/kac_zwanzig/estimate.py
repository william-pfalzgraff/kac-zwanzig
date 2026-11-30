"""Estimators of the velocity autocorrelation function and its derivative from sampled trajectories.

Ensemble average over ``n_traj`` independent canonical initial conditions::

    R(t)  = (1/n) sum_n v_n(t) v_n(0)                 raw VACF
    C(t)  = R(t)/R(0)            ("sample" normalization, default; C(0) = 1 exactly)
    C(t)  = R(t)/(kT/M)          ("exact" normalization)

Derivative estimators, analytic (exact per trajectory, no finite differences)::

    acc:  (1/n) sum_n dv_n/dt(t) v_n(0)               <v'(t) v(0)>
    sym:  average of acc and  -(1/n) sum_n v_n(t) dv_n/dt(0)   (stationarity partner)

and numerical, with a differentiation rule ``D`` (default :func:`numpy.gradient` with
``edge_order=2``) applied
to sampled velocities as a simulation would::

    acc:  <(D v)(t) v(0)>  =  D C (t)                   (exact identity for linear D)
    sym:  (1/2) [ D C (t)  -  D_s <v(t) v(s)> |_{s=0} ]

The partner term needs the cross-correlations ``R_s(t) = <v(t) v(s)>`` at a few offsets
``s = j dt`` (``fd_offsets``, default ``j = -2..2``).  Stationarity would make them
``R(t - s)``, which would turn the numerical sym estimator into the acc one; with a
finite sample they carry their own noise, which is the point of symmetrizing, so they
are accumulated separately while sampling.  ``D`` is chosen afterwards
(:meth:`VACFEstimate.cdot`, :meth:`System.inversion_data`), so one sample serves any rule
whose stencil fits in the offset window.

Collapsed form.  Substituting ``v_n(t) = sum_k [alpha_kn cos + beta_kn sin]`` gives
``R(t) = sum_k [abar_k cos(nu_k t) + bbar_k sin(nu_k t)]`` with
``abar_k = (1/n) sum_n alpha_kn v_n(0)``, so the ``n_t x n_traj`` trajectory array is
never formed; cost ``O(N (n_traj + n_t))``.

Groups ("blocks").  The trajectories are split into ``n_blocks`` independent groups and a
complete raw estimate is kept per group.  The group spread gives standard errors
(:meth:`VACFEstimate.stderr`), and resampling groups with replacement gives a bootstrap
(:meth:`VACFEstimate.bootstrap`) whose replicate curves keep the time correlation of the
noise and handle the ratio normalization exactly.  This is *not* the block averaging used
on single long MD time series: the groups here are independent by construction.

Noise statistics (Gaussian process, first-order propagation through the ratio)::

    exact  normalization:  Var[C(t)] = (1 + C^2)/n,   Cov = (C(t-t') + C(t)C(t'))/n
    sample normalization:  Var[C(t)] = (1 - C^2)/n,   Cov = (C(t-t') - C(t)C(t'))/n
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field
from math import factorial
from typing import Optional, Union

import numpy as np

from .bath import _T_CHUNK, cos_sum
from .propagate import acceleration, velocity
from .sample import default_chunk, iter_sample_modes
from .system import DEFAULT_FD_OFFSETS, System

Numerical = Union[None, bool, Callable]

default_numerical_derivative = functools.partial(np.gradient, edge_order=2)
"""The rule ``numerical=True`` selects: ``np.gradient(x, dt, edge_order=2)``, second order everywhere."""


# --- choosing dC/dt ----------------------------------------------------------------

def _resolve_numerical(numerical: Numerical) -> Optional[Callable]:
    if numerical is None or numerical is False:
        return None
    if numerical is True:
        return default_numerical_derivative
    if callable(numerical):
        return numerical
    raise TypeError("numerical must be None, True, or a callable f(x, dt) -> dx/dt")


def _rule_name(f: Callable) -> str:
    base = getattr(f, "func", f)            # functools.partial
    name = getattr(base, "__name__", type(base).__name__)
    kw = getattr(f, "keywords", None) if base is not f else None
    return name + (f"({', '.join(f'{k}={v!r}' for k, v in kw.items())})" if kw else "")


def _apply_rule(f: Callable, x: np.ndarray, dt: float, what: str) -> np.ndarray:
    y = np.asarray(f(x, dt), dtype=float)
    if y.shape != x.shape:
        raise ValueError(f"numerical derivative of {what} returned shape {y.shape}, expected {x.shape}; "
                         "the rule must be called as f(x, dt) and return an array like x (as np.gradient does)")
    return y


def check_offsets(offsets) -> np.ndarray:
    """Validate ``fd_offsets``: consecutive integers containing 0, at least two of them."""
    o = np.asarray(offsets)
    if o.ndim != 1 or o.size < 2 or not np.all(np.asarray(o, dtype=float) == np.round(o)):
        raise ValueError("fd_offsets must be a 1-d sequence of at least two integers")
    o = o.astype(int)
    if not np.all(np.diff(o) == 1) or 0 not in o:
        raise ValueError("fd_offsets must be consecutive increasing integers that include 0, e.g. (-2, -1, 0, 1, 2)")
    return o


def partner_derivative(window: np.ndarray, offsets, dt: float, numerical: Numerical = True) -> np.ndarray:
    """``D_s <v(t) v(s)>`` at ``s = 0`` from cross-correlations on the offset window.

    Parameters
    ----------
    window : ndarray, shape (n_offsets, n_t)
        ``window[j] = <v(t) v(offsets[j] dt)>`` (normalized like ``C``).
    offsets : sequence of int
    dt : float
    numerical : True or callable
        The rule ``f(x, dt)``, applied along the offset axis; its value at ``s = 0`` is kept.

    Notes
    -----
    A linear rule is reduced once to weights (by applying it to unit vectors), which is
    checked against a direct application on the largest column; a rule that fails the
    check is applied column by column instead.
    """
    f = _resolve_numerical(numerical)
    if f is None:
        raise ValueError("partner_derivative needs a numerical rule")
    o = check_offsets(offsets)
    window = np.asarray(window, dtype=float)
    if window.ndim != 2 or window.shape[0] != o.size:
        raise ValueError(f"window must have shape (n_offsets={o.size}, n_t)")
    i0 = int(np.flatnonzero(o == 0)[0])

    def at0(x):
        try:
            return _apply_rule(f, x, dt, "the offset window")[i0]
        except ValueError as e:
            raise ValueError(f"{e}  (offset window has {o.size} points {tuple(o)}; widen fd_offsets "
                             "when sampling if the rule needs a longer stencil)") from e

    eye = np.eye(o.size)
    w = np.array([at0(eye[j]) for j in range(o.size)])
    P = w @ window
    j = int(np.argmax(np.abs(window).sum(axis=0)))
    direct = at0(window[:, j].copy())
    if not np.isclose(direct, P[j], rtol=1e-9, atol=1e-12 * (np.abs(window[:, j]).max() / dt + 1e-300)):
        P = np.array([at0(window[:, k].copy()) for k in range(window.shape[1])])
    return P


def select_derivative(derivative: Union[str, Callable], C: np.ndarray, dt: float,
                      numerical: Numerical = None, *, Cdot_acc=None, Cdot_sym=None,
                      window=None, offsets=None, exact=None):
    """Form ``dC/dt`` for the given estimator choice.  Shared by every caller that picks a derivative.

    Parameters
    ----------
    derivative : {"acc", "sym", "exact", "fd2", "fd4", "fd6"} or callable
        A callable is shorthand for ``derivative="acc", numerical=<callable>``.
    C : ndarray
        The (sampled or exact) normalized VACF on a uniform grid of spacing ``dt``.
    numerical : None, True or callable ``f(x, dt)``
        ``None``: the analytic estimators ``Cdot_acc`` / ``Cdot_sym``.  ``True``:
        :func:`numpy.gradient` with ``edge_order=2``.  A callable with the same calling
        convention, e.g. plain ``np.gradient`` (first order at the ends) or
        :func:`kac_zwanzig.finite_difference`.
    Cdot_acc, Cdot_sym : ndarray or callable returning one, optional
        Analytic estimators (needed only when ``numerical`` is None).
    window : ndarray or callable returning one, optional
        ``<v(t) v(s)>`` on the offsets, shape ``(n_offsets, n_t)`` (needed for numerical sym).
    offsets : sequence of int, optional
    exact : ndarray or callable returning one, optional
        The exact ``dC/dt`` (for ``derivative="exact"``).

    Returns
    -------
    (ndarray, str)
        ``dC/dt`` and a short label of what was used.
    """
    get = lambda x: x() if callable(x) else x
    if callable(derivative):
        if numerical is not None and numerical is not False:
            raise ValueError("give the rule either as derivative=<callable> or as numerical=, not both")
        derivative, numerical = "acc", derivative
    f = _resolve_numerical(numerical)
    C = np.asarray(C, dtype=float)
    if derivative == "exact" or derivative.startswith("fd"):
        if f is not None:
            raise ValueError(f"numerical= applies to the 'acc' and 'sym' estimators, not to {derivative!r}")
        if derivative == "exact":
            if exact is None:
                raise ValueError("the exact derivative is not available here")
            return np.asarray(get(exact), dtype=float), "exact"
        try:
            order = int(derivative[2:])
        except ValueError:
            raise ValueError(f"unknown derivative {derivative!r}") from None
        return finite_difference(C, dt, order=order), derivative
    if derivative not in ("acc", "sym"):
        raise ValueError(f"unknown derivative {derivative!r}")
    if f is None:
        src = Cdot_acc if derivative == "acc" else Cdot_sym
        if src is None:
            raise ValueError(f"the analytic {derivative!r} estimator is not available here; pass numerical=")
        return np.asarray(get(src), dtype=float), derivative
    if dt is None:
        raise ValueError("a numerical derivative needs a uniform time grid")
    label = f"{derivative} (numerical: {_rule_name(f)})"
    acc = _apply_rule(f, C, dt, "C")
    if derivative == "acc":
        return acc, label
    win = get(window)
    if win is None:
        raise ValueError("the numerical 'sym' estimator needs <v(t) v(s)> on the offset window; "
                         "sample with fd_offsets (the default) on a uniform grid")
    return 0.5 * (acc - partner_derivative(win, offsets, dt, f)), label


def _trig_eval(nu: np.ndarray, t: np.ndarray, Wc: np.ndarray, Ws: np.ndarray, chunk: int = _T_CHUNK) -> np.ndarray:
    """``cos(t nu) @ Wc + sin(t nu) @ Ws`` for weight matrices of shape ``(n_modes, m)``; returns ``(n_t, m)``."""
    out = np.empty((t.size, Wc.shape[1]))
    for s in range(0, t.size, chunk):
        arg = np.multiply.outer(t[s:s + chunk], nu)
        out[s:s + chunk] = np.cos(arg) @ Wc + np.sin(arg) @ Ws
    return out


def _uniform_dt(t: np.ndarray) -> Optional[float]:
    if t.size < 2:
        return None
    dt = float(t[1] - t[0])
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-8, atol=1e-12):
        return None
    return dt


def _normalize(R, Rdot_acc, Rdot_sym, R0, normalization, kT_over_M):
    if normalization == "sample":
        s = R0
    elif normalization == "exact":
        s = kT_over_M
    else:
        raise ValueError("normalization must be 'sample' or 'exact'")
    return R / s, Rdot_acc / s, Rdot_sym / s


@dataclass
class BootstrapResult:
    """Replicate curves from resampling groups of trajectories with replacement.

    Attributes
    ----------
    C, Cdot_acc, Cdot_sym : ndarray, shape (n_boot, n_t)
        One normalized curve per replicate, in the estimate's normalization.
    t : ndarray
    window_offsets : ndarray or None
        Offsets of the cross-correlation window (see :meth:`window`).

    The window replicates, ``(n_boot, n_offsets, n_t)``, are formed on demand by
    :meth:`window` rather than stored.
    """
    t: np.ndarray
    C: np.ndarray
    Cdot_acc: np.ndarray
    Cdot_sym: np.ndarray
    window_offsets: Optional[np.ndarray] = None
    window_dt: Optional[float] = None
    _weights: Optional[np.ndarray] = field(default=None, repr=False)        # (n_boot, n_blocks), includes 1/norm
    _blocks_Rwin: Optional[np.ndarray] = field(default=None, repr=False)    # (n_blocks, n_offsets, n_t), raw

    @property
    def n_boot(self) -> int:
        return self.C.shape[0]

    def window(self, b: Optional[int] = None) -> Optional[np.ndarray]:
        """Normalized ``<v(t) v(s)>`` window of replicate ``b`` ``(n_offsets, n_t)``, or of all replicates."""
        if self._blocks_Rwin is None:
            return None
        if b is None:
            return np.einsum("rb,bjt->rjt", self._weights, self._blocks_Rwin)
        return np.tensordot(self._weights[b], self._blocks_Rwin, axes=1)

    def cdot(self, b: int, derivative: Union[str, Callable] = "acc", numerical: Numerical = None,
             exact=None) -> np.ndarray:
        """``dC/dt`` of replicate ``b`` with the given estimator (see :func:`select_derivative`)."""
        dt = self.window_dt if self.window_dt is not None else _uniform_dt(self.t)
        return select_derivative(derivative, self.C[b], dt, numerical, Cdot_acc=self.Cdot_acc[b],
                                 Cdot_sym=self.Cdot_sym[b], window=lambda: self.window(b),
                                 offsets=self.window_offsets, exact=exact)[0]

    def _pick(self, which):
        return {"C": self.C, "acc": self.Cdot_acc, "sym": self.Cdot_sym}[which]

    def std(self, which: str = "C") -> np.ndarray:
        """Bootstrap standard deviation at each time (a standard error for the pooled estimate)."""
        return self._pick(which).std(axis=0, ddof=1)

    def band(self, which: str = "C", level: float = 0.95):
        """Pointwise percentile band ``(lower, upper)`` at the given confidence level."""
        a = 100 * (1 - level) / 2
        x = self._pick(which)
        return np.percentile(x, a, axis=0), np.percentile(x, 100 - a, axis=0)

    def covariance(self, which: str = "C") -> np.ndarray:
        """Bootstrap covariance matrix across times, shape ``(n_t, n_t)``."""
        return np.cov(self._pick(which).T)


@dataclass
class VACFEstimate:
    """A sampled VACF with derivative estimates, per-group raw sums, standard errors and a bootstrap.

    Attributes
    ----------
    t : ndarray
    C, Cdot_acc, Cdot_sym : ndarray
        Pooled normalized estimates: the VACF, the ``<v'(t) v(0)>`` derivative estimator and
        its symmetrized version.
    n_traj : int
    normalization : {"sample", "exact"}
    R0 : float
        Sampled ``<v(0)^2>``.
    block_sizes : ndarray, shape (n_blocks,)
        Trajectories in each group.
    blocks_R, blocks_Racc, blocks_Rsym : ndarray, shape (n_blocks, n_t)
        Raw (unnormalized) per-group estimates.
    blocks_R0 : ndarray, shape (n_blocks,)
        Raw per-group ``<v(0)^2>``.
    kT_over_M : float
    window_offsets : ndarray of int or None
        Offsets ``j`` (in units of ``window_dt``) of the cross-correlation window
        ``<v(t) v(j dt)>`` used by the numerical sym estimator; ``None`` if not sampled.
    window_dt : float or None
    blocks_Rwin : ndarray, shape (n_blocks, n_offsets, n_t), or None
        Raw per-group window.
    """
    t: np.ndarray
    C: np.ndarray
    Cdot_acc: np.ndarray
    Cdot_sym: np.ndarray
    n_traj: int
    normalization: str
    R0: float
    block_sizes: np.ndarray
    blocks_R: np.ndarray
    blocks_Racc: np.ndarray
    blocks_Rsym: np.ndarray
    blocks_R0: np.ndarray
    kT_over_M: float
    window_offsets: Optional[np.ndarray] = None
    window_dt: Optional[float] = None
    blocks_Rwin: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_blocks(self) -> int:
        return self.block_sizes.size

    def _scale(self, R0):
        return R0 if self.normalization == "sample" else self.kT_over_M

    @property
    def C_window(self) -> Optional[np.ndarray]:
        """Pooled normalized ``<v(t) v(s)>`` on the offset window, shape ``(n_offsets, n_t)``.

        Row ``window_offsets == 0`` is ``C`` itself.
        """
        if self.blocks_Rwin is None:
            return None
        w = self.block_sizes / self.block_sizes.sum()
        return np.tensordot(w, self.blocks_Rwin, axes=1) / self._scale(self.R0)

    @property
    def blocks_C_window(self) -> Optional[np.ndarray]:
        """Per-group normalized windows, shape ``(n_blocks, n_offsets, n_t)``."""
        if self.blocks_Rwin is None:
            return None
        s = self.blocks_R0[:, None, None] if self.normalization == "sample" else self.kT_over_M
        return self.blocks_Rwin / s

    def cdot(self, derivative: Union[str, Callable] = "acc", numerical: Numerical = None,
             exact=None) -> np.ndarray:
        """``dC/dt`` from this estimate with the chosen estimator.

        Parameters
        ----------
        derivative : {"acc", "sym", "exact", "fd2", "fd4", "fd6"} or callable
            ``"acc"`` / ``"sym"``: the asymmetric ``<v'(t) v(0)>`` or symmetrized estimator.
            ``"fdN"``: :func:`finite_difference` of order ``N`` applied to ``C``.  A callable
            is shorthand for ``"acc"`` with ``numerical=<callable>``.
        numerical : None, True or callable ``f(x, dt)``
            ``None`` (default): velocity derivatives are exact.  ``True``: they are taken
            with :func:`numpy.gradient` and ``edge_order=2``.  Or any rule with that calling
            convention, e.g. plain ``np.gradient``.  For ``"sym"`` the rule is also
            applied along the offset window (so its stencil must fit in ``window_offsets``).
        exact : ndarray, optional
            The exact ``dC/dt`` (only for ``derivative="exact"``).

        Notes
        -----
        ``numpy.gradient`` is one-sided at the ends.  With the default ``edge_order=2`` the
        error of the numerical acc estimate at ``t = 0`` is ``O(dt^3)`` (C is even); plain
        ``np.gradient`` (``edge_order=1``) gives about ``-Gamma(0) dt/2`` there instead.
        :func:`finite_difference` uses the even extension and gives exactly 0.  The identity
        ``D C = <(D v)(t) v(0)>`` holds for any *linear* rule; a nonlinear one is still
        applied to ``C``.
        """
        return select_derivative(derivative, self.C, self.window_dt or _uniform_dt(self.t), numerical,
                                 Cdot_acc=self.Cdot_acc, Cdot_sym=self.Cdot_sym,
                                 window=lambda: self.C_window, offsets=self.window_offsets, exact=exact)[0]

    def _normalized_blocks(self):
        out = [_normalize(self.blocks_R[b], self.blocks_Racc[b], self.blocks_Rsym[b], self.blocks_R0[b],
                          self.normalization, self.kT_over_M) for b in range(self.n_blocks)]
        return (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]))

    @property
    def blocks_C(self) -> np.ndarray:
        """Per-group normalized VACF estimates, shape ``(n_blocks, n_t)``."""
        return self._normalized_blocks()[0]

    @property
    def blocks_Cdot_acc(self) -> np.ndarray:
        return self._normalized_blocks()[1]

    @property
    def blocks_Cdot_sym(self) -> np.ndarray:
        return self._normalized_blocks()[2]

    def stderr(self, which: str = "C") -> np.ndarray:
        """Standard error of the pooled estimate from the spread of the group estimates."""
        b = {"C": 0, "acc": 1, "sym": 2}[which]
        return self._normalized_blocks()[b].std(axis=0, ddof=1) / np.sqrt(self.n_blocks)

    def bootstrap(self, n_boot: int = 1000, seed: Optional[int] = None,
                  rng: Optional[np.random.Generator] = None) -> BootstrapResult:
        """Resample the groups of trajectories with replacement and re-form the pooled estimates.

        Each replicate draws ``n_blocks`` groups with replacement, pools their raw sums
        (weighted by group size) and normalizes, so the ratio ``R(t)/R(0)`` is handled
        exactly and the replicate curves keep the time correlation of the noise.  Use the
        replicates to put error bars on anything computed *from* ``C`` and ``dC/dt``, e.g.
        a memory kernel recovered by a solver.

        Parameters
        ----------
        n_boot : int
            Number of replicates.
        seed, rng : optional
            Random state.

        Returns
        -------
        BootstrapResult
            ``.C``, ``.Cdot_acc``, ``.Cdot_sym`` of shape ``(n_boot, n_t)``; ``.std()``, ``.band()``;
            ``.cdot(b, derivative, numerical)`` for replicate ``b`` with any estimator,
            including the numerical ones (the offset window is resampled with the same groups).

        Notes
        -----
        With ``B`` groups the bootstrap distribution is built from ``B`` distinct curves, so
        use ``n_blocks >= 50`` (the default) when you intend to bootstrap.
        """
        if self.n_blocks < 2:
            raise ValueError("bootstrap needs at least two groups of trajectories")
        rng = np.random.default_rng(seed) if rng is None else rng
        B = self.n_blocks
        counts = rng.multinomial(B, np.full(B, 1.0 / B), size=n_boot).astype(float)   # (n_boot, B)
        W = counts * self.block_sizes[None, :]
        tot = W.sum(axis=1, keepdims=True)
        R = (W @ self.blocks_R) / tot
        Racc = (W @ self.blocks_Racc) / tot
        Rsym = (W @ self.blocks_Rsym) / tot
        R0 = (W @ self.blocks_R0) / tot[:, 0]
        s = R0[:, None] if self.normalization == "sample" else self.kT_over_M
        weights = W / (tot * s) if self.blocks_Rwin is not None else None
        return BootstrapResult(self.t, R / s, Racc / s, Rsym / s, self.window_offsets, self.window_dt,
                               weights, self.blocks_Rwin)


def vacf_ensemble(system: System, t, n_traj: int, rng: np.random.Generator,
                  normalization: str = "sample", n_blocks: int = 50,
                  chunk: Optional[int] = None, dtype=np.float64,
                  fd_offsets=DEFAULT_FD_OFFSETS) -> VACFEstimate:
    """Ensemble VACF and derivative estimates from ``n_traj`` fresh canonical samples (collapsed form).

    Parameters
    ----------
    system : System
    t : array_like
        Output times.
    n_traj : int
        Number of independent trajectories.
    rng : numpy.random.Generator
    normalization : {"sample", "exact"}
    n_blocks : int
        Number of independent groups the trajectories are split into (for standard errors
        and the bootstrap).  Cheap: each group adds one evaluation of a cosine series.
    chunk : int, optional
        Trajectories per memory chunk.
    fd_offsets : sequence of int or None
        Offsets ``j`` at which ``<v(t) v(j dt)>`` is also accumulated, for the numerical
        sym estimator (consecutive integers including 0; default ``-2..2``, enough for
        :func:`numpy.gradient` and 4th-order central differences; ``edge_order=2`` needs at
        least 3 offsets).  Negative offsets are
        legitimate because the dynamics are reversible; use ``range(0, 5)`` to mimic data
        recorded only forward of each time origin.  Requires a uniform ``t``; on a
        non-uniform grid the default is skipped (an explicit value raises).  ``None`` skips it.

    Returns
    -------
    VACFEstimate
    """
    t = np.asarray(t, dtype=float).ravel()
    nu = system.nu
    n_modes = nu.size
    if chunk is None:
        chunk = default_chunk(system)
    n_blocks = max(1, min(n_blocks, n_traj))
    sizes = np.full(n_blocks, n_traj // n_blocks)
    sizes[: n_traj - sizes.sum()] += 1

    dt = _uniform_dt(t)
    offsets = None
    if fd_offsets is not None:
        if dt is None:
            if fd_offsets is not DEFAULT_FD_OFFSETS:
                raise ValueError("fd_offsets needs a uniform time grid")
        else:
            offsets = check_offsets(fd_offsets)
    n_off = 0 if offsets is None else offsets.size
    if n_off:
        s_arg = np.multiply.outer(offsets * dt, nu)          # (n_off, n_modes)
        cs, ss = np.cos(s_arg), np.sin(s_arg)

    abar = np.zeros((n_blocks, n_modes))
    bbar = np.zeros((n_blocks, n_modes))
    gbar = np.zeros((n_blocks, n_modes))
    dbar = np.zeros((n_blocks, n_modes))
    Abar = np.zeros((n_blocks, n_modes, n_off))                # <alpha_k v(s_j)>
    Bbar = np.zeros((n_blocks, n_modes, n_off))                # <beta_k v(s_j)>
    for b, nb in enumerate(sizes):
        for alpha, beta in iter_sample_modes(system, int(nb), rng, chunk, dtype):
            v0 = alpha.sum(axis=0)                     # v_n(0)
            vd0 = (nu[:, None] * beta).sum(axis=0)      # dv_n/dt(0)
            abar[b] += alpha @ v0
            bbar[b] += beta @ v0
            gbar[b] += alpha @ vd0
            dbar[b] += beta @ vd0
            if n_off:
                vs = cs @ alpha + ss @ beta            # v_n(s_j), shape (n_off, chunk)
                Abar[b] += alpha @ vs.T
                Bbar[b] += beta @ vs.T
        for arr in (abar, bbar, gbar, dbar, Abar, Bbar):
            arr[b] /= nb

    # One pass over cos(nu t), sin(nu t) for every group and every series.
    #   R    = cos.a + sin.b          Racc = cos.(nu b) - sin.(nu a)
    #   P    = cos.g + sin.d          (partner <v(t) v'(0)>)
    #   R_s  = cos.A_s + sin.B_s      (window)
    B = n_blocks
    Wc = np.concatenate([abar.T, (nu * bbar).T, gbar.T, Abar.transpose(1, 0, 2).reshape(n_modes, B * n_off)], axis=1)
    Ws = np.concatenate([bbar.T, -(nu * abar).T, dbar.T, Bbar.transpose(1, 0, 2).reshape(n_modes, B * n_off)], axis=1)
    out = _trig_eval(nu, t, Wc, Ws)                            # (n_t, 3B + B n_off)
    blocks_R = out[:, :B].T.copy()
    blocks_Racc = out[:, B:2 * B].T.copy()
    blocks_P = out[:, 2 * B:3 * B].T
    blocks_Rsym = 0.5 * (blocks_Racc - blocks_P)
    blocks_R0 = abar.sum(axis=1)
    blocks_Rwin = out[:, 3 * B:].T.reshape(B, n_off, t.size).copy() if n_off else None

    kT_over_M = system.kT / system.M
    w = sizes / sizes.sum()
    R, Racc, Rsym, R0 = w @ blocks_R, w @ blocks_Racc, w @ blocks_Rsym, float(w @ blocks_R0)
    C, Cacc, Csym = _normalize(R, Racc, Rsym, R0, normalization, kT_over_M)
    return VACFEstimate(t, C, Cacc, Csym, n_traj, normalization, R0, sizes.astype(float),
                        blocks_R, blocks_Racc, blocks_Rsym, blocks_R0, kT_over_M,
                        offsets, dt if n_off else None, blocks_Rwin)


def vacf_direct(system: System, t, alpha: np.ndarray, beta: np.ndarray, normalization: str = "sample"):
    """Reference estimator that forms the trajectories explicitly.  Returns ``(C, Cdot_acc, Cdot_sym)``."""
    t = np.asarray(t, dtype=float).ravel()
    v = velocity(system, t, alpha, beta)
    a = acceleration(system, t, alpha, beta)
    v0 = alpha.sum(axis=0)
    vd0 = (system.nu[:, None] * beta).sum(axis=0)
    R = (v * v0[:, None]).mean(axis=0)
    Racc = (a * v0[:, None]).mean(axis=0)
    Rsym = 0.5 * (Racc - (v * vd0[:, None]).mean(axis=0))
    R0 = float((v0 ** 2).mean())
    return _normalize(R, Racc, Rsym, R0, normalization, system.kT / system.M)


# --- time-origin averaging (demonstration only: the finite bath is integrable) --------

def vacf_time_average(v: np.ndarray, n_lags: int) -> np.ndarray:
    """Raw time-origin-averaged autocorrelation of ONE uniformly sampled trajectory.

    ``R[m] = mean_i v[i+m] v[i]`` for ``m < n_lags``, by FFT.  Normalize with ``R[0]`` or
    ``kT/M`` as for the ensemble estimator.  For the Kac-Zwanzig bath this estimator does
    *not* converge to the canonical VACF as the trajectory grows: each mode's energy is
    conserved, so ``R -> (kT/M) sum_k a_k^2 E_k cos(nu_k t)`` with ``E_k`` fixed
    exponential variates, leaving a floor ``Var = (kT/M)^2 sum_k a_k^4 cos^2(nu_k t)``.
    """
    v = np.asarray(v, dtype=float).ravel()
    n = v.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(v, nfft)
    R = np.fft.irfft(F * np.conj(F), nfft)[:n_lags]
    return R / (n - np.arange(n_lags))


def time_average_floor(system: System, t) -> np.ndarray:
    """Predicted standard deviation of the infinitely long time average (exact normalization)."""
    nu, a2 = system.spectral_measure()
    return np.sqrt(cos_sum(a2 ** 2, 2 * nu, t) / 2 + (a2 ** 2).sum() / 2)   # sum a^4 cos^2 = sum a^4 (1 + cos 2 nu t)/2


# --- noise statistics --------------------------------------------------------------

def predicted_variance(C_exact: np.ndarray, n_traj: int, normalization: str = "sample") -> np.ndarray:
    """Variance of the normalized VACF estimator at each time, from the exact normalized ``C``."""
    C = np.asarray(C_exact, dtype=float)
    if normalization == "sample":
        return np.maximum(1.0 - C ** 2, 0.0) / n_traj      # clip: C(0) = 1 + round-off would give a tiny negative
    if normalization == "exact":
        return (1.0 + C ** 2) / n_traj
    raise ValueError("normalization must be 'sample' or 'exact'")


def predicted_covariance(C_exact: np.ndarray, n_traj: int, normalization: str = "sample") -> np.ndarray:
    """Covariance matrix of the estimator on a *uniform* time grid starting at ``t = 0``."""
    C = np.asarray(C_exact, dtype=float)
    n = C.size
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    lag = C[idx]
    outer = np.outer(C, C)
    if normalization == "sample":
        return (lag - outer) / n_traj
    if normalization == "exact":
        return (lag + outer) / n_traj
    raise ValueError("normalization must be 'sample' or 'exact'")


def predicted_variance_derivative(Cdot_exact: np.ndarray, K0_over_M: float, n_traj: int) -> np.ndarray:
    """Variance of the ``acc`` derivative estimator with exact normalization: ``(K0/M + Cdot^2)/n``."""
    return (K0_over_M + np.asarray(Cdot_exact, dtype=float) ** 2) / n_traj


# --- finite differences ------------------------------------------------------------

def fd_weights(offsets, deriv: int = 1) -> np.ndarray:
    """Finite-difference weights for ``d^deriv/dt^deriv`` on integer ``offsets`` (unit spacing)."""
    s = np.asarray(offsets, dtype=float)
    n = s.size
    A = np.vander(s, n, increasing=True).T   # A[m, i] = s_i^m
    rhs = np.zeros(n)
    rhs[deriv] = factorial(deriv)
    return np.linalg.solve(A, rhs)


def finite_difference(C, dt: float, order: int = 2, even: bool = True) -> np.ndarray:
    """``dC/dt`` on a uniform grid by central differences of the given (even) order.

    With ``even=True`` the origin is handled by the symmetry ``C(-t) = C(t)``, so the
    same central stencil applies at ``t = 0`` (and gives exactly zero there).  The last
    ``order/2`` points use one-sided stencils of the same order.
    """
    C = np.asarray(C, dtype=float).ravel()
    if order % 2 or order < 2:
        raise ValueError("order must be a positive even integer")
    h = order // 2
    n = C.size
    if n < order + 1:
        raise ValueError("too few points for the requested order")
    w = fd_weights(np.arange(-h, h + 1))
    if even:
        ext = np.concatenate([C[h:0:-1], C])
        left = np.convolve(ext, w[::-1], mode="valid")     # values for indices 0 .. n-1-h
        out = np.empty(n)
        out[: n - h] = left
        out[0] = 0.0                                        # exact by symmetry
    else:
        out = np.empty(n)
        out[h: n - h] = np.convolve(C, w[::-1], mode="valid")
        for i in range(h):
            wi = fd_weights(np.arange(-i, order + 1 - i))
            out[i] = wi @ C[: order + 1]
    for i in range(n - h, n):
        back = n - 1 - i
        wi = fd_weights(np.arange(-(order - back), back + 1))
        out[i] = wi @ C[n - order - 1:]
    return out / dt
