"""Regression: stale ensemble Fourier caches after SSCHA reweighting.

``Ensemble.update_weights`` (real space) refreshes ``u_disps``,
``sscha_forces`` and ``rho`` but leaves ``u_disps_qspace`` and
``sscha_forces_qspace`` at the generating dynamical matrix. The q-space
Lanczos used to read those caches as they were, which combined the NEW
weights and mode basis with the OLD displacement / harmonic-force fields: no
error, but shifted spectra (about 28% on X_q and Y_q in the Gamma toy).

These tests check against an explicit Fourier transform of the current
real-space arrays (independent of the cache code), with:

* the Gamma reproducer from the bug report,
* a multi-q case (SnTe 2x2x2, changed centroid and force constants),
* the update_weights_fourier path, which must agree with the real-space one,
* the no-reweight case, which must be unchanged,
* the atom-Fourier interpolation constructor and both distributed loaders
  (master-scatter and build-on-all-ranks, on the linear-memory path), single
  rank.
"""
from __future__ import print_function

import os

import numpy as np
import pytest

import cellconstructor as CC
import cellconstructor.Phonons
import cellconstructor.Structure

import sscha
import sscha.Ensemble

from tdscha import JuliaExt

pytestmark = pytest.mark.skipif(
    not JuliaExt.available(), reason="Julia extension not available")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'test_julia', 'data')
NQIRR = 3
T = 250
RTOL = 1e-10


def _rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / \
        max(np.linalg.norm(np.asarray(b)), 1e-300)


def _ft(ens, arr):
    """Explicit Bloch transform of a real-space ensemble array.

    Uses python-sscha's own Julia ``vector_r2q`` when it is reachable (fully
    independent of the tdscha code under test), the tdscha mirror otherwise.
    """
    v = np.ascontiguousarray(np.reshape(arr, (ens.N, -1)), dtype=np.float64)
    try:
        jl = sscha.Ensemble.julia.Main
        return np.array(jl.vector_r2q(v, ens.q_grid, ens.itau, ens.r_lat))
    except Exception:
        from tdscha.QSpaceLanczos import QSpaceLanczos
        return QSpaceLanczos._vector_r2q(
            v, ens.q_grid, ens.itau, ens.r_lat, ens.dyn_0.structure.N_atoms)


def _snapshot(ens):
    return {k: np.array(getattr(ens, k), copy=True) for k in
            ("rho", "u_disps", "sscha_forces", "forces", "xats",
             "forces_qspace", "u_disps_original_qspace")}


def _assert_real_space_untouched(ens, snap):
    for k, v in snap.items():
        assert np.array_equal(getattr(ens, k), v), \
            "{} was modified by the q-space constructor".format(k)


def _assert_caches_current(ens):
    """The q-space caches equal the transform of the CURRENT real arrays."""
    assert _rel(ens.u_disps_qspace, _ft(ens, ens.u_disps)) < RTOL
    assert _rel(ens.sscha_forces_qspace, _ft(ens, ens.sscha_forces)) < RTOL


def _perturbed(dyn, scale=1.07, shift=0.015):
    d1 = dyn.Copy()
    for iq in range(len(d1.dynmats)):
        d1.dynmats[iq] = d1.dynmats[iq] * scale
    d1.structure.coords[0, 0] += shift
    d1.structure.coords[-1, 1] -= shift
    return d1


def _snte_ensemble():
    dyn = CC.Phonons.Phonons(os.path.join(DATA_DIR, "dyn_gen_pop1_"), NQIRR)
    ens = sscha.Ensemble.Ensemble(dyn, T)
    ens.load_bin(DATA_DIR, 1)
    return dyn, ens


# --------------------------------------------------------------------------
# Gamma reproducer of the bug report
# --------------------------------------------------------------------------
def test_gamma_reproducer_is_fixed():
    from tdscha.QSpaceLanczos import QSpaceLanczos

    np.random.seed(0)
    s = CC.Structure.Structure(2)
    s.has_unit_cell = True
    s.unit_cell = 5 * np.eye(3)
    s.atoms = ["Si", "Si"]
    s.coords[1] = [1.1, 1.4, 1.9]
    s.build_masses()
    d = CC.Phonons.Phonons(s, 1)
    d.dynmats[0][:] = .15 * np.kron([[1, -1], [-1, 1]], np.eye(3))
    e = sscha.Ensemble.Ensemble(d, 300)
    e.generate(8)
    e.forces[:] = -.1 * e.u_disps.reshape(8, 2, 3) ** 3
    e.init()
    d1 = d.Copy()
    d1.dynmats[0] *= 1.1
    d1.structure.coords[0, 0] += .02
    d1.structure.coords[1, 0] -= .02
    e.update_weights(d1, 300)

    x, f = _ft(e, e.u_disps), _ft(e, e.sscha_forces)

    snap = _snapshot(e)
    lanc = QSpaceLanczos(e)
    _assert_real_space_untouched(e, snap)
    _assert_caches_current(e)

    # Same object built from explicitly fresh caches: identical fields.
    e.u_disps_qspace = x
    e.sscha_forces_qspace = f
    fresh = QSpaceLanczos(e)
    assert _rel(lanc.X_q, fresh.X_q) < RTOL
    assert _rel(lanc.Y_q, fresh.Y_q) < RTOL
    assert np.array_equal(e.rho, snap["rho"])


# --------------------------------------------------------------------------
# Multi-q, real ensemble
# --------------------------------------------------------------------------
def test_multiq_real_space_reweight():
    from tdscha.QSpaceLanczos import QSpaceLanczos

    dyn, ens = _snte_ensemble()
    d1 = _perturbed(dyn)
    ens.update_weights(d1, T)

    snap = _snapshot(ens)
    lanc = QSpaceLanczos(ens)
    _assert_real_space_untouched(ens, snap)
    _assert_caches_current(ens)

    # Independent X_q: project the explicit transform by hand.
    m = np.repeat(np.sqrt(dyn.structure.get_masses_array()), 3)
    u_q = _ft(ens, ens.u_disps)
    for iq in range(lanc.n_q):
        X_ref = (u_q[:, :, iq] * CC.Units.A_TO_BOHR * m[None, :]) @ \
            np.conj(lanc.pols_q[:, :, iq])
        assert _rel(lanc.X_q[iq], X_ref) < RTOL


def test_fourier_and_real_space_reweight_agree():
    from tdscha.QSpaceLanczos import QSpaceLanczos

    dyn, ens_r = _snte_ensemble()
    _, ens_f = _snte_ensemble()
    d1 = _perturbed(dyn)
    ens_r.update_weights(d1, T)
    ens_f.update_weights_fourier(d1, T)

    lr = QSpaceLanczos(ens_r)
    lf = QSpaceLanczos(ens_f)
    assert _rel(lf.X_q, lr.X_q) < RTOL
    # Y_q contains the rho-weighted mean force; the two update paths give
    # rho that agree only to ~1e-12.
    assert _rel(lf.Y_q, lr.Y_q) < 1e-8


def test_no_reweight_is_unchanged():
    from tdscha.QSpaceLanczos import QSpaceLanczos

    _, ens = _snte_ensemble()
    u_before = np.array(ens.u_disps_qspace, copy=True)
    f_before = np.array(ens.sscha_forces_qspace, copy=True)
    QSpaceLanczos(ens)
    assert np.array_equal(ens.u_disps_qspace, u_before)
    # Same product, units applied in a different order: last-bit noise only
    assert _rel(ens.sscha_forces_qspace, f_before) < 1e-14


def test_changed_cell_is_refused():
    from tdscha.QSpaceLanczos import QSpaceLanczos

    dyn, ens = _snte_ensemble()
    d1 = dyn.Copy()
    # Bypass update_weights: only the cell/geometry check is exercised.
    d1.structure.unit_cell = d1.structure.unit_cell * 1.01
    d1.structure.coords = d1.structure.coords * 1.01
    d1.q_tot = [q / 1.01 for q in d1.q_tot]
    ens.current_dyn = d1
    with pytest.raises(ValueError):
        QSpaceLanczos(ens)


# --------------------------------------------------------------------------
# Interpolation constructor and distributed loaders
# --------------------------------------------------------------------------
FINE = (4, 4, 4)


def _af_reference():
    import tdscha.QSpaceAtomFourier as AF

    dyn, ens = _snte_ensemble()
    d1 = _perturbed(dyn, shift=0.0)
    ens.update_weights(d1, T)
    lanc = AF.QSpaceAtomFourierLanczos(ens, fine_mesh=FINE,
                                       allow_unstable=True)
    _assert_caches_current(ens)
    return dyn, d1, ens, lanc


def test_atom_fourier_constructor_uses_current_caches():
    dyn, d1, ens, lanc = _af_reference()
    from tdscha.QSpaceLanczos import QSpaceLanczos
    plain = QSpaceLanczos(ens)
    assert _rel(lanc.X_q, plain.X_q) < RTOL
    assert _rel(lanc.Y_q, plain.Y_q) < RTOL


def test_distributed_loaders_use_current_caches():
    pytest.importorskip("mpi4py")
    import tdscha.QSpaceLanczos as QL
    import tdscha.QSpaceAtomFourier as AF
    import cellconstructor.Settings as Parallel
    if Parallel.GetNProc() != 1:
        pytest.skip("single-rank check of the loader construction path")

    dyn, d1, ens, ref = _af_reference()
    from tdscha.QSpaceLanczos import QSpaceLanczos
    plain = QSpaceLanczos(ens)

    # The loaders reweight with update_weights_fourier (linear-memory path):
    # rho agrees with the real-space update to ~1e-12, which enters Y_q only
    # through the weighted mean force.
    scattered = QL.load_distributed_tdscha(
        DATA_DIR, 1, dyn, T, final_dyn=d1, use_symmetries=False)
    assert _rel(scattered.X_q, plain.X_q) < RTOL
    assert _rel(scattered.Y_q, plain.Y_q) < 1e-8
    legacy = QL.load_distributed_tdscha(
        DATA_DIR, 1, dyn, T, final_dyn=d1, use_symmetries=False,
        fourier_weights=False)
    assert _rel(legacy.X_q, plain.X_q) < RTOL
    assert _rel(legacy.Y_q, plain.Y_q) < RTOL

    everywhere = AF.load_distributed_atom_fourier_tdscha(
        DATA_DIR, 1, dyn, T, FINE, final_dyn=d1, use_symmetries=False,
        allow_unstable=True)
    assert _rel(everywhere.X_q, ref.X_q) < RTOL
    assert _rel(everywhere.Y_q, ref.Y_q) < 1e-8
