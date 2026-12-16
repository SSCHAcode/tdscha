"""
Q-Space Lanczos Module
======================

This module implements the Lanczos algorithm in q-space (Bloch basis) to exploit
momentum conservation and block structure from Bloch's theorem. This gives a
speedup of ~N_cell over the real-space implementation.

Key differences from the real-space DynamicalLanczos.Lanczos:
- Psi vector is complex128 (Hermitian Lanczos with sesquilinear inner product)
- Two-phonon sector uses (q1, q2) pairs constrained by q1+q2 = q_pert + G
- Symmetries are point-group only (translations handled by Fourier transform)
- Requires Julia extension (tdscha_qspace.jl)

References:
    Implementation plan: implementation_plan.md
    Parent class: DynamicalLanczos.py
"""

from __future__ import print_function
from __future__ import division

import sys, os
import time
import inspect
import warnings
import numpy as np

import cellconstructor as CC
import cellconstructor.Phonons
import cellconstructor.symmetries
import cellconstructor.Methods

import tdscha.DynamicalLanczos as DL
import cellconstructor.Settings as Parallel
from cellconstructor.Settings import ParallelPrint as print

import sscha.Ensemble

# MPI support for distributed mode
__MPI4PY__ = False
try:
    import mpi4py.MPI
    __MPI4PY__ = True
except ImportError:
    pass

# The Julia runtime is booted lazily by JuliaExt at the first actual use
# (tdscha_qspace.jl is included by JuliaExt.get_main()), so that importing
# tdscha.QSpaceLanczos stays fast.
import tdscha.JuliaExt as JuliaExt

# Deprecated alias kept for backward compatibility: it only tells whether a
# Julia backend is installed, the runtime is not initialized at import time.
__JULIA_EXT__ = JuliaExt.available()

try:
    import spglib
    __SPGLIB__ = True
except ImportError:
    __SPGLIB__ = False

# Capability probes for the two companion packages. The q-space path needs
# features that only exist in newer CellConstructor / python-sscha releases;
# the probes let this module degrade with an explicit warning instead of dying
# on a TypeError or an AttributeError deep inside __init__ when installed next
# to an older one. They are cheap and evaluated once at import.
#
# These will be removed in favour of a version pin in requirements.txt and
# pyproject.toml once the companion features are released: today no published
# version of either package exposes them, so a pin cannot be written yet.
# See CellConstructor PR #126 and python-sscha PR #428.


def _cc_has_q_only():
    try:
        return "q_only" in inspect.signature(
            CC.Phonons.Phonons.DiagonalizeSupercell).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _ensemble_supports_light():
    """True if python-sscha exposes the linear q-space ensemble API."""
    try:
        return "qspace_light" in inspect.signature(
            sscha.Ensemble.Ensemble.__init__).parameters
    except Exception:
        return False


def _ensemble_has_qspace_cache_api(ensemble_cls):
    """True if the ensemble class can rebuild its q-space caches.

    Accepts the deprecated private name so that a python-sscha predating the
    public rename still works.
    """
    return (hasattr(ensemble_cls, "refresh_qspace_caches_from_real_space")
            or hasattr(ensemble_cls, "_refresh_qspace_caches_from_real_space"))


_CC_HAS_Q_ONLY = _cc_has_q_only()


# Constants
__EPSILON__ = 1e-12
__RyToK__ = 157887.32400374097
TYPE_DP = np.double


def check_numpy_version():
    """Refuse to run the q-space Lanczos under a NumPy that corrupts it.

    NumPy 1.26.4 on Python 3.14 lets a masked product alias its input and
    silently mutates the Krylov vectors (see
    ``numpy1_python314_qspace_issue.md``).  The corruption is NOT detectable
    from the Hermiticity invariant: on a full 12288-configuration CsSnI3
    ensemble the failing environment returns ``b - c == 0`` exactly and
    still gives ``b[0] = 4.53e-4`` instead of the correct ``1.13e-7`` --
    two orders of magnitude above the largest possible two-phonon
    eigenvalue.  The run completes, the coefficients are finite, and the
    spectrum is wrong.

    Raised at the start of every Lanczos recursion rather than at import, so
    that analysis code which only reads stored coefficients keeps working
    under any NumPy.

    Raises
    ------
    RuntimeError
        If the NumPy major version is below 2.
    """
    major = int(np.__version__.split(".")[0])
    if major < 2:
        raise RuntimeError(
            "The q-space Lanczos cannot be run with NumPy %s.\n\n"
            "NumPy 1.x on this interpreter aliases the masked metric "
            "products and silently corrupts the Krylov vectors: the "
            "recursion completes with finite coefficients and with b == c "
            "to machine precision, but the coefficients -- and therefore "
            "the spectrum -- are wrong (see "
            "numpy1_python314_qspace_issue.md).\n\n"
            "Install NumPy >= 2 in this environment, or prepend one to "
            "PYTHONPATH (and pass '-x PYTHONPATH' to mpirun so that every "
            "rank inherits it)." % np.__version__)


# Number of Krylov vectors retained by run_FT(optimized=True).  The
# non-reorthogonalized three-term recurrence only ever reads basis_Q[-1],
# basis_Q[-2] (and the matching P/s_norm entries), so three is already one
# more than it needs; the extra slot keeps the restart path -- which resumes
# from [-1]/[-2] after load_status -- comfortably inside the window.  Same
# convention as DynamicalLanczos.run_FT(optimized=True).
_KEEP_BASIS_OPTIMIZED = 3


def find_q_index(q_target, q_points, bg, tol=1e-6):
    """Find the index of q_target in q_points up to a reciprocal lattice vector.

    Parameters
    ----------
    q_target : ndarray(3,)
        The q-point to find (Cartesian coordinates).
    q_points : ndarray(n_q, 3)
        Array of q-points.
    bg : ndarray(3, 3)
        Reciprocal lattice vectors / (2*pi), rows are vectors.
    tol : float
        Tolerance for matching.

    Returns
    -------
    int
        Index of the matching q-point.
    """
    for iq, q in enumerate(q_points):
        dist = CC.Methods.get_min_dist_into_cell(bg, q_target, q)
        if dist < tol:
            return iq
    raise ValueError("Could not find q-point {} in the q-point list".format(q_target))


class QSpaceLanczos(DL.Lanczos):
    """Q-space Lanczos for spectral calculations exploiting Bloch's theorem.

    This class works in the q-space mode basis to exploit momentum conservation,
    reducing the psi vector size by ~N_cell and the anharmonic computation by ~N_cell.

    Only Wigner formalism is supported. Requires Julia extension.
    """

    # Attributes that ``load_distributed_tdscha`` must carry from the master
    # to the worker ranks on top of the common q-space state.  Subclasses that
    # add their own structure (see QSpaceAtomFourierLanczos) list it here so
    # the distributed loader stays a single code path: the master builds these
    # once and broadcasts them, rather than every rank rebuilding them and
    # risking a degenerate-subspace gauge mismatch between ranks.
    _DISTRIBUTED_EXTRA_ATTRS = ()

    def __init__(self, ensemble, lo_to_split=None, **kwargs):
        """Initialize the Q-Space Lanczos.

        Parameters
        ----------
        ensemble : sscha.Ensemble.Ensemble
            The SSCHA ensemble.
        lo_to_split : string, ndarray, or None
            LO-TO splitting mode. If None (default), LO-TO splitting correction
            is neglected. If "random", a random direction is used. If an ndarray,
            it specifies the q-direction for the LO-TO splitting correction.
        **kwargs
            Additional keyword arguments passed to the parent Lanczos class.
        """
        # Force Wigner and Julia mode
        kwargs['mode'] = DL.MODE_FAST_JULIA
        kwargs['use_wigner'] = True

        self.ensemble = ensemble
        super().__init__(ensemble, unwrap_symmetries=False, lo_to_split=lo_to_split, **kwargs)

        if not JuliaExt.available():
            raise ImportError(
                "QSpaceLanczos requires Julia. Install with: pip install juliacall"
            )
        self.use_wigner = True

        # -- Add the q-space attributes --
        qspace_attrs = [
            'q_points', 'n_q', 'n_bands', 'w_q', 'pols_q',
            'mode_iq', 'mode_band',
            'valid_modes_q', 'X_q', 'Y_q',
            'iq_pert', 'q_pair_map', 'unique_pairs',
            '_psi_size', '_block_offsets_a', '_block_offsets_b', '_block_sizes',
            '_qspace_sym_data', '_qspace_sym_q_map', 'n_syms_qspace',
            # Distributed mode attributes
            '_distributed', '_N_global', '_N_eff_global', '_N_local',
        ]
        self.__total_attributes__.extend(qspace_attrs)

        # If ensemble is None, perform a bare initialization like the parent
        if ensemble is None:
            # Declared above but never assigned on this path: the non-master
            # ranks of the distributed loader go through here, so reading them
            # would raise AttributeError instead of returning "not available".
            self.mode_iq = None
            self.mode_band = None
            return

        # == 1. Get q-space eigenmodes ==
        # q_only=True never allocates the (3N,3N) supercell polarization matrix.
        # It returns (w_array, mode_iq, mode_band, w_q, pols_q); w_q/pols_q are
        # bitwise identical to the legacy return_qmodes=True outputs. mode_iq /
        # mode_band map the sorted supercell mode index k -> (iq, band) and are
        # kept for Phase F3.
        # Older CellConstructor releases have no q_only: fall back to
        # return_qmodes, which computes the same w_q/pols_q but does allocate
        # the dense (3N,3N). Probing the signature keeps this module usable
        # against an unpatched CellConstructor instead of raising TypeError.
        if _CC_HAS_Q_ONLY:
            w_array, mode_iq, mode_band, w_q, pols_q = self.dyn.DiagonalizeSupercell(
                q_only=True, lo_to_split=lo_to_split)
        else:
            warnings.warn(
                "This CellConstructor has no DiagonalizeSupercell(q_only=True): "
                "falling back to return_qmodes=True, which allocates the dense "
                "(3N,3N) supercell polarization matrix. The q-space path will "
                "give the same numbers but will not be linear in memory.")
            w_array, e_pols_sc, w_q, pols_q = self.dyn.DiagonalizeSupercell(
                return_qmodes=True, lo_to_split=lo_to_split)
            del e_pols_sc
            mode_iq = None
            mode_band = None

        self.mode_iq = mode_iq      # (3N,) intp: supercell mode -> q index
        self.mode_band = mode_band  # (3N,) intp: supercell mode -> band index
        self.q_points = np.array(self.dyn.q_tot)  # (n_q, 3)
        self.n_q = len(self.q_points)
        self.n_bands = 3 * self.uci_structure.N_atoms  # uniform band count
        self.w_q = w_q        # (n_bands, n_q) from DiagonalizeSupercell
        self.pols_q = pols_q  # (3*n_at, n_bands, n_q) complex eigenvectors

        # The masses needs to be restricted to the primitive cell only
        self.m = self.m[:self.n_bands]

        # Build valid_modes_q mask for acoustic mode exclusion
        # Always apply translation-based mask at Gamma (iq=0)
        masses_uc = self.dyn.structure.get_masses_array()
        self.valid_modes_q = np.ones((self.n_bands, self.n_q), dtype=bool)
        trans_mask = CC.Methods.get_translations(np.real(self.pols_q[:, :, 0]), masses_uc)
        self.valid_modes_q[:, 0] = ~trans_mask

        # If ignore_small_w is True, also mask small frequencies at ALL q-points
        if ensemble.ignore_small_w:
            for iq in range(self.n_q):
                small_freq_mask = np.abs(self.w_q[:, iq]) < CC.Phonons.__EPSILON_W__
                self.valid_modes_q[:, iq] &= ~small_freq_mask

        # == 2. Bloch transform ensemble data ==
        self._bloch_transform_ensemble()

        # Q-space specific state (set by build_q_pair_map)
        self.iq_pert = None
        self.q_pair_map = None
        self.unique_pairs = None
        self._psi_size = None
        self._block_offsets_a = None
        self._block_offsets_b = None
        self._block_sizes = None

        # Symmetry data for q-space
        self._qspace_sym_data = None
        self._qspace_sym_q_map = None
        self.n_syms_qspace = 0

        # Distributed mode attributes (for MPI configuration distribution)
        self._distributed = False
        self._N_global = self.N
        self._N_eff_global = self.N_eff
        self._N_local = self.N

        # -- Pin the real-space array slots to None --
        #
        # As of Phase F2 these arrays are NEVER allocated on the q-space path:
        # `_init_realspace` is overridden below to a no-op, so the base class
        # skips the supercell diagonalization, `pols` (3*N_sc x n_modes), the
        # `psi` working vector (n_modes + n_modes*(n_modes+1)/2 ~ (3N)^2), and
        # X/Y/u_tilde/f_tilde entirely. They keep their empty scalar-block
        # defaults; we pin them to None so the downstream None-guards behave:
        #  * self.psi must be None so run_FT / QSpaceKPM.run_KPM raise their
        #    explicit ValueError until reset_q() sizes psi at the q-space size.
        #  * load_distributed_tdscha frees X/Y via `if qlanc.X is not None`.
        # Everything the q-space algorithm needs lives in X_q, Y_q, pols_q, w_q
        # and rho. None of QSpaceLanczos / QSpaceKPM / QSpaceHessian ever reads
        # self.pols / X / Y / u_tilde / f_tilde (verified by grep, Phase F2).
        self.pols = None
        self.psi = None
        self.X = None
        self.Y = None
        self.u_tilde = None
        self.f_tilde = None

    def _init_realspace(self, ensemble, unwrap_symmetries, select_modes, lo_to_split):
        """Override: skip the base-class real-space preprocessing entirely.

        The direct real-space Lanczos allocates the (3N,3N) polarization matrix,
        the X/Y projections and the O((3N)^2) psi vector here. The q-space path
        needs none of it -- it does its own single q_only diagonalization and
        Bloch-transforms the ensemble into X_q/Y_q -- so this is a no-op. This is
        the seam that keeps any (3N,3N)-order array from ever being allocated on
        the QSpaceLanczos / QSpaceHessian / QSpaceKPM construction path.
        """
        return

    def _bloch_transform_ensemble(self):
        """Bloch transform the ensemble displacements and forces into q-space mode basis.

        Computes X_q and Y_q from the ensemble u_disps_qspace and forces_qspace.
        Uses sscha.Ensemble implementation for the Fourier transform via Julia.

        The forces are the anharmonic residual: f - f_SSCHA - <f - f_SSCHA>,
        matching the preprocessing done in DynamicalLanczos.__init__.
        """
        # Ensure the q-space caches describe the same current dynamical matrix
        # as the real-space ensemble data. update_weights() refreshes the
        # real-space SSCHA forces but historically leaves sscha_forces_qspace
        # stale; update_weights_fourier() does the converse. Refresh from
        # real-space only after a real-space update, by Fourier transforming
        # the real-space arrays themselves: unlike Ensemble.init(), this keeps
        # the displacements referenced to current_dyn's centroids (init()
        # would reset them to dyn_0's) and does not clobber rho,
        # sscha_energies or the u_disps_original baseline. On the
        # Fourier/light path the q-space cache is already authoritative, so
        # the refresh is skipped and memory stays O(Nq).
        qspace_cache_current = bool(getattr(
            self.ensemble, "_last_weight_update_fourier", False))
        if self.ensemble.u_disps_qspace is None or not qspace_cache_current:
            refresh = getattr(
                self.ensemble, "refresh_qspace_caches_from_real_space",
                getattr(self.ensemble,
                        "_refresh_qspace_caches_from_real_space", None))
            if refresh is None:
                raise AttributeError(
                    "This ensemble has no refresh_qspace_caches_from_real_space(): "
                    "the q-space path needs a python-sscha that provides the "
                    "q-space cache API (qspace_light / update_weights_fourier). "
                    "Install the matching python-sscha, or build the Lanczos "
                    "from a real-space ensemble instead.")
            if not self.ensemble.fourier_gradient:
                if Parallel.am_i_the_master():
                    print("Ensemble checking: computing Fourier transform of "
                          "displacements and forces...")
                self.ensemble.fourier_gradient = True
            # The ensemble raises its own coherence marker: this package must
            # not reach into Ensemble.__dict__ to flip private state.
            refresh()

        # Unit conversion factors
        # Target: Bohr (u) and Ry/Bohr (f)
        u_conv = 1.0
        f_conv = 1.0
        if self.ensemble.units == "default":
            u_conv = CC.Units.A_TO_BOHR
            f_conv = 1.0 / CC.Units.A_TO_BOHR
        elif self.ensemble.units == "hartree":
            raise NotImplementedError(
                "units='hartree' is not supported on the q-space path: the "
                "Fourier caches (u_disps_qspace, forces_qspace, "
                "sscha_forces_qspace) are built with Ry/Angstrom conversion "
                "factors and Ensemble.convert_units does not update them. "
                "Convert the ensemble back to default units first.")

        # Mass scaling factors (sqrt(m) for u, 1/sqrt(m) for f)
        # We use self.dyn.structure corresponding to unit cell
        m_uc = self.dyn.structure.get_masses_array()
        sqrt_m = np.sqrt(m_uc)
        sqrt_m_3 = np.repeat(sqrt_m, 3) # (3*nat_uc,)

        # Compute the average from the SAME q-space residual used below.
        # get_average_forces() reads the real-space SSCHA cache, which can be
        # stale after update_weights_fourier(); get_fourier_forces() reads
        # forces_qspace - sscha_forces_qspace and therefore stays coherent.
        f_mean_uc = self.ensemble.get_fourier_forces(
            get_error=False).reshape((-1, 3))  # Ry/Angstrom
        # Symmetrize the average force
        qe_sym = CC.symmetries.QE_Symmetry(self.dyn.structure)
        qe_sym.SetupQPoint()
        qe_sym.SymmetrizeVector(f_mean_uc)
        f_mean_flat = f_mean_uc.ravel()  # (3*nat_uc,) in Ry/Angstrom

        # Fourier transform of the constant (tiled) average force:
        # At Gamma: f_mean_q[Gamma] = sqrt(n_cell) * f_mean_uc
        # At q != Gamma: f_mean_q[q] = 0
        n_cell = np.prod(self.dyn.GetSupercell())
        f_mean_q_gamma = np.sqrt(n_cell) * f_mean_flat  # (3*nat_uc,) complex

        # Allocate q-space arrays
        self.X_q = np.zeros((self.n_q, self.N, self.n_bands), dtype=np.complex128)
        self.Y_q = np.zeros((self.n_q, self.N, self.n_bands), dtype=np.complex128)

        # Projection loop
        for iq in range(self.n_q):
            # Retrieve ensemble q-space data (N, 3*nat_uc)
            # Apply conversions and mass scaling
            u_tilde_q = self.ensemble.u_disps_qspace[:, :, iq] * (u_conv * sqrt_m_3[None, :])

            # Anharmonic force residual: f - f_SSCHA (both in Ry/Angstrom in q-space)
            delta_f_q = (self.ensemble.forces_qspace[:, :, iq]
                         - self.ensemble.sscha_forces_qspace[:, :, iq])

            # Subtract the average force (only non-zero at Gamma)
            if iq == 0:
                delta_f_q = delta_f_q - f_mean_q_gamma[None, :]

            # Convert to Ry/Bohr and mass-scale
            f_tilde_q = delta_f_q * (f_conv / sqrt_m_3[None, :])

            # Project onto eigenvector basis: X_q[iq, config, nu] = sum_a conj(pols_q[a, nu, iq]) * u_tilde_q[config, a]
            # pols_q shape: (3*nat_uc, n_bands, n_q)
            pol_iq = self.pols_q[:, :, iq]  # (3*nat_uc, n_bands)

            self.X_q[iq, :, :] = u_tilde_q @ np.conj(pol_iq)
            self.Y_q[iq, :, :] = f_tilde_q @ np.conj(pol_iq)

    def build_q_pair_map(self, iq_pert):
        """Find all (iq1, iq2) pairs satisfying q1 + q2 = q_pert + G.

        Parameters
        ----------
        iq_pert : int
            Index of the perturbation q-point.
        """
        bg = self.uci_structure.get_reciprocal_vectors() / (2 * np.pi)
        q_pert = self.q_points[iq_pert]

        self.iq_pert = iq_pert
        self.q_pair_map = np.zeros(self.n_q, dtype=np.int32)

        for iq1 in range(self.n_q):
            q_target = q_pert - self.q_points[iq1]
            found = False
            for iq2 in range(self.n_q):
                if CC.Methods.get_min_dist_into_cell(bg, q_target, self.q_points[iq2]) < 1e-6:
                    self.q_pair_map[iq1] = iq2
                    found = True
                    break
            if not found:
                raise ValueError(
                    "Could not find partner for q1={} with q_pert={}".format(
                        self.q_points[iq1], q_pert))

        # Unique pairs: iq1 <= iq2 (avoids double-counting)
        self.unique_pairs = []
        for iq1 in range(self.n_q):
            iq2 = self.q_pair_map[iq1]
            if iq1 <= iq2:
                self.unique_pairs.append((iq1, iq2))

        # Pre-compute block layout
        self._compute_block_layout()

    def _compute_block_layout(self):
        """Pre-compute the block offsets and sizes for the psi vector."""
        nb = self.n_bands
        n_pairs = len(self.unique_pairs)

        # Compute block sizes
        self._block_sizes = []
        for iq1, iq2 in self.unique_pairs:
            if iq1 < iq2:
                self._block_sizes.append(nb * nb)  # full block
            else:  # iq1 == iq2
                self._block_sizes.append(nb * (nb + 1) // 2)  # upper triangle

        # R sector: n_bands entries
        r_size = nb

        # a' sector offsets
        self._block_offsets_a = []
        offset = r_size
        for size in self._block_sizes:
            self._block_offsets_a.append(offset)
            offset += size

        # b' sector offsets
        self._block_offsets_b = []
        for size in self._block_sizes:
            self._block_offsets_b.append(offset)
            offset += size

        self._psi_size = offset

    def get_psi_size(self):
        """Return the total size of the psi vector."""
        if self._psi_size is None:
            raise ValueError("Must call build_q_pair_map first")
        return self._psi_size

    def get_static_psi_size(self):
        """Return psi size for the static layout: [R, one W sector].

        This equals the end of the a' sector, i.e. the start of b'.
        """
        return self._block_offsets_b[0]

    def get_block_offset(self, pair_idx, sector='a'):
        """Get the offset into psi for a given pair index.

        Parameters
        ----------
        pair_idx : int
            Index into self.unique_pairs.
        sector : str
            'a' for a' sector, 'b' for b' sector.
        """
        if sector == 'a':
            return self._block_offsets_a[pair_idx]
        else:
            return self._block_offsets_b[pair_idx]

    def get_block_size(self, pair_idx):
        """Get the number of entries for this pair."""
        return self._block_sizes[pair_idx]

    def get_R1_q(self):
        """Extract R^(1) from psi (n_bands complex entries at q_pert)."""
        return self.psi[:self.n_bands].copy()

    def _unpack_upper_triangle(self, flat_data, n):
        """Unpack upper triangle storage into a full (n, n) matrix.

        Storage order: for i in range(n): M[i, i:] stored contiguously.
        Off-diagonal: M[j, i] = M[i, j] — the diagonal-pair (q, q) blocks are
        complex SYMMETRIC in the bilinear convention (q1 + q2 = q_pert), not
        Hermitian: the implied reverse block is the transpose.
        """
        mat = np.zeros((n, n), dtype=np.complex128)
        idx = 0
        for i in range(n):
            length = n - i
            mat[i, i:] = flat_data[idx:idx + length]
            idx += length
        # Fill lower triangle (symmetric, no conjugation)
        for i in range(n):
            mat[i + 1:, i] = mat[i, i + 1:]
        return mat

    def _pack_upper_triangle(self, mat, n):
        """Pack a full (n, n) matrix into upper triangle storage."""
        size = n * (n + 1) // 2
        flat = np.zeros(size, dtype=np.complex128)
        idx = 0
        for i in range(n):
            length = n - i
            flat[idx:idx + length] = mat[i, i:]
            idx += length
        return flat

    def get_block(self, pair_idx, sector='a', source=None):
        """Reconstruct full (n_bands, n_bands) matrix from psi storage.

        Parameters
        ----------
        pair_idx : int
            Index into self.unique_pairs.
        sector : str
            'a' or 'b'.
        source : ndarray or None
            If provided, read from this array instead of self.psi.

        Returns
        -------
        ndarray(n_bands, n_bands), complex128
        """
        nb = self.n_bands
        iq1, iq2 = self.unique_pairs[pair_idx]
        offset = self.get_block_offset(pair_idx, sector)
        size = self.get_block_size(pair_idx)

        data = self.psi if source is None else source
        raw = data[offset:offset + size]

        if iq1 < iq2:
            # Full block, row-major
            return raw.reshape(nb, nb).copy()
        else:
            # Upper triangle storage
            return self._unpack_upper_triangle(raw, nb)

    def get_a1_block(self, pair_idx):
        """Get the a'(1) block for pair_idx."""
        return self.get_block(pair_idx, 'a')

    def get_b1_block(self, pair_idx):
        """Get the b'(1) block for pair_idx."""
        return self.get_block(pair_idx, 'b')

    def set_block_in_psi(self, pair_idx, matrix, sector, target_psi):
        """Write a (n_bands, n_bands) block into the target psi vector.

        Parameters
        ----------
        pair_idx : int
        matrix : ndarray(n_bands, n_bands)
        sector : str ('a' or 'b')
        target_psi : ndarray — the psi vector to write into
        """
        nb = self.n_bands
        iq1, iq2 = self.unique_pairs[pair_idx]
        offset = self.get_block_offset(pair_idx, sector)

        if iq1 < iq2:
            # Full block
            target_psi[offset:offset + nb * nb] = matrix.ravel()
        else:
            # Upper triangle
            target_psi[offset:offset + self.get_block_size(pair_idx)] = \
                self._pack_upper_triangle(matrix, nb)

    # ====================================================================
    # Step 4: Mask for Hermitian inner product
    # ====================================================================
    def mask_dot_wigner(self, debug=False):
        """Build the mask for Hermitian inner product with upper-triangle storage.

        For full blocks (iq1 < iq2): factor 2 for the conjugate block (iq2, iq1).
        For diagonal blocks (iq1 == iq2): off-diagonal factor 2, diagonal factor 1.

        Returns
        -------
        ndarray(psi_size,), float64
        """
        mask = np.ones(self.get_psi_size(), dtype=np.float64)

        for pair_idx, (iq1, iq2) in enumerate(self.unique_pairs):
            offset_a = self.get_block_offset(pair_idx, 'a')
            offset_b = self.get_block_offset(pair_idx, 'b')
            size = self.get_block_size(pair_idx)

            if iq1 < iq2:
                # Full block: factor 2 for the conjugate block
                mask[offset_a:offset_a + size] = 2
                mask[offset_b:offset_b + size] = 2
            else:  # iq1 == iq2, upper triangle storage
                nb = self.n_bands
                idx_a = offset_a
                idx_b = offset_b
                for i in range(nb):
                    # Diagonal element: factor 1
                    mask[idx_a] = 1
                    mask[idx_b] = 1
                    idx_a += 1
                    idx_b += 1
                    # Off-diagonal elements: factor 2
                    for j in range(i + 1, nb):
                        mask[idx_a] = 2
                        mask[idx_b] = 2
                        idx_a += 1
                        idx_b += 1

        return mask

    # ====================================================================
    # Step 5: Harmonic operator
    # ====================================================================
    def apply_L1_FT(self, transpose=False):
        """Apply the harmonic part of L in q-space (Wigner formalism).

        L_harm is block-diagonal:
          R sector: -(w_q_pert[nu])^2 * R[nu]
          a' sector: -(w1 - w2)^2 * a'
          b' sector: -(w1 + w2)^2 * b'

        Returns
        -------
        ndarray(psi_size,), complex128
        """
        out = np.zeros(self.get_psi_size(), dtype=np.complex128)

        if self.ignore_harmonic:
            return out

        # R sector — mask acoustic modes
        w_qp = self.w_q[:, self.iq_pert]  # (n_bands,)
        v_pert = self.valid_modes_q[:, self.iq_pert]
        out[:self.n_bands] = -(w_qp ** 2) * self.psi[:self.n_bands]
        out[:self.n_bands] *= v_pert  # zero out acoustic

        # a' and b' sectors — mask pairs involving acoustic modes
        for pair_idx, (iq1, iq2) in enumerate(self.unique_pairs):
            w1 = self.w_q[:, iq1]  # (n_bands,)
            w2 = self.w_q[:, iq2]  # (n_bands,)
            v1 = self.valid_modes_q[:, iq1]
            v2 = self.valid_modes_q[:, iq2]
            valid_mask = np.outer(v1, v2)

            a_block = self.get_a1_block(pair_idx)
            b_block = self.get_b1_block(pair_idx)

            w_minus2 = np.subtract.outer(w1, w2) ** 2  # (n_bands, n_bands)
            w_plus2 = np.add.outer(w1, w2) ** 2

            self.set_block_in_psi(pair_idx, -w_minus2 * a_block * valid_mask, 'a', out)
            self.set_block_in_psi(pair_idx, -w_plus2 * b_block * valid_mask, 'b', out)

        return out

    # ====================================================================
    # Step 6: Anharmonic operator
    # ====================================================================
    def _safe_bose_and_mask(self, iq):
        """Compute Bose-Einstein occupation for bands at iq, masking acoustic modes.

        Returns
        -------
        n : ndarray(n_bands,)
            Bose-Einstein occupation; 0 for acoustic modes.
        valid : ndarray(n_bands,), bool
            True for non-acoustic bands.
        """
        w = self.w_q[:, iq]
        valid = self.valid_modes_q[:, iq]
        n = np.zeros_like(w)
        if self.T > __EPSILON__:
            n[valid] = 1.0 / (np.exp(w[valid] * __RyToK__ / self.T) - 1.0)
        return n, valid

    def get_chi_minus_q(self):
        """Get chi^- for each unique pair as a list of (n_bands, n_bands) matrices.

        chi^-_{nu1, nu2} = (w1 - w2)(n1 - n2) / (2 * w1 * w2)
        Entries involving acoustic modes (w < acoustic_eps) are set to 0.
        """
        chi_list = []
        for iq1, iq2 in self.unique_pairs:
            w1 = self.w_q[:, iq1]
            w2 = self.w_q[:, iq2]
            n1, v1 = self._safe_bose_and_mask(iq1)
            n2, v2 = self._safe_bose_and_mask(iq2)
            # Outer mask: both bands must be non-acoustic
            valid_mask = np.outer(v1, v2)

            w1_mat = np.tile(w1, (self.n_bands, 1)).T
            w2_mat = np.tile(w2, (self.n_bands, 1))
            n1_mat = np.tile(n1, (self.n_bands, 1)).T
            n2_mat = np.tile(n2, (self.n_bands, 1))

            # Safe division: use np.where to avoid 0/0
            denom = 2.0 * w1_mat * w2_mat
            chi = np.where(valid_mask,
                           (w1_mat - w2_mat) * (n1_mat - n2_mat) / np.where(valid_mask, denom, 1.0),
                           0.0)
            chi_list.append(chi)
        return chi_list

    def get_chi_plus_q(self):
        """Get chi^+ for each unique pair as a list of (n_bands, n_bands) matrices.

        chi^+_{nu1, nu2} = (w1 + w2)(1 + n1 + n2) / (2 * w1 * w2)
        Entries involving acoustic modes (w < acoustic_eps) are set to 0.
        """
        chi_list = []
        for iq1, iq2 in self.unique_pairs:
            w1 = self.w_q[:, iq1]
            w2 = self.w_q[:, iq2]
            n1, v1 = self._safe_bose_and_mask(iq1)
            n2, v2 = self._safe_bose_and_mask(iq2)
            valid_mask = np.outer(v1, v2)

            w1_mat = np.tile(w1, (self.n_bands, 1)).T
            w2_mat = np.tile(w2, (self.n_bands, 1))
            n1_mat = np.tile(n1, (self.n_bands, 1)).T
            n2_mat = np.tile(n2, (self.n_bands, 1))

            denom = 2.0 * w1_mat * w2_mat
            chi = np.where(valid_mask,
                           (w1_mat + w2_mat) * (1 + n1_mat + n2_mat) / np.where(valid_mask, denom, 1.0),
                           0.0)
            chi_list.append(chi)
        return chi_list

    def _pair_kernel(self):
        """Two-phonon perturbation blocks Upsilon^(1), one per unique pair.

        alpha[iq1, iq2] = 2 [sqrt(-chi^-/2) a' - sqrt(chi^+/2) b'], in the
        mode basis of the Lanczos mesh. The Upsilon-u legs of the vertex
        estimator are applied later, on the ensemble mesh, by the f_Y filter
        (see apply_anharmonic_FT): with interpolation those legs are coarse
        samples, and filtering after the fold keeps L exactly Hermitian for
        every ensemble.
        """
        chi_minus_list = self.get_chi_minus_q()
        chi_plus_list = self.get_chi_plus_q()
        blocks = []
        for pair_idx in range(len(self.unique_pairs)):
            a_block = self.get_a1_block(pair_idx)
            b_block = self.get_b1_block(pair_idx)
            blocks.append(2.0 * (
                np.sqrt(-0.5 * chi_minus_list[pair_idx]) * a_block
                - np.sqrt(+0.5 * chi_plus_list[pair_idx]) * b_block))
        return blocks

    def _f_Y(self, w_q, valid_modes_q):
        """f_Y = 2 w / (1 + 2 n) per (band, q); zero on masked modes."""
        f_Y = np.zeros_like(w_q)
        n = np.zeros_like(w_q)
        if self.T > __EPSILON__:
            n[valid_modes_q] = 1.0 / (np.exp(
                w_q[valid_modes_q] * __RyToK__ / self.T) - 1.0)
        f_Y[valid_modes_q] = (2.0 * w_q[valid_modes_q]
                              / (1.0 + 2.0 * n[valid_modes_q]))
        return f_Y

    # ------------------------------------------------------------------
    # Ensemble mesh. The stochastic averages are always taken on the mesh
    # of the ensemble supercell. For a commensurate calculation it is the
    # Lanczos mesh itself and the fold/unfold below are the identity; the
    # interpolated subclass overrides these three methods only.
    # ------------------------------------------------------------------
    def _ensemble_mesh(self):
        """(w_q, valid_modes_q, unique_pairs, q_pair_map, iq_pert) of the
        mesh on which the ensemble averages are computed."""
        return (self.w_q, self.valid_modes_q, self.unique_pairs,
                self.q_pair_map, self.iq_pert)

    def _fold(self, blocks):
        """Map pair blocks from the Lanczos mesh to the ensemble mesh."""
        return blocks

    def _unfold(self, blocks):
        """Map pair blocks from the ensemble mesh back to the Lanczos mesh."""
        return blocks

    def _flatten_blocks(self, blocks):
        """Flatten a list of (n_bands, n_bands) blocks into a contiguous array.

        Uses Fortran (column-major) order to match Julia's column-major storage.
        """
        return np.concatenate([b.ravel(order='F') for b in blocks])

    def _unflatten_blocks(self, flat):
        """Inverse of _flatten_blocks (column-major (n_bands, n_bands) blocks)."""
        nb = self.n_bands
        return [flat[i:i + nb * nb].reshape(nb, nb, order='F')
                for i in range(0, len(flat), nb * nb)]

    def apply_anharmonic_FT(self, transpose=False, **kwargs):
        """Apply the anharmonic part of L in q-space (Wigner formalism).

        Fold the pair perturbation onto the ensemble mesh, average the
        anharmonic forces over the ensemble (Julia), unfold the two-phonon
        response, and assemble the output psi vector.

        Returns
        -------
        ndarray(psi_size,), complex128
        """
        # If both D3 and D4 are ignored, return zero
        if self.ignore_v3 and self.ignore_v4:
            return np.zeros(self.get_psi_size(), dtype=np.complex128)

        R1 = self.get_R1_q()
        # If D3 is ignored, zero out R1 so that D3 weight is zero
        if self.ignore_v3:
            R1 = np.zeros_like(R1)

        # Upsilon-u legs (f_Y filter) on the ensemble mesh
        w_q, valid_modes_q, pairs, _, _ = self._ensemble_mesh()
        f_Y = self._f_Y(w_q, valid_modes_q)
        alpha1_blocks = [f_Y[:, iq1][:, None] * block * f_Y[:, iq2][None, :]
                         for block, (iq1, iq2)
                         in zip(self._fold(self._pair_kernel()), pairs)]

        f_pert, d2v_blocks = self._call_julia_qspace(
            R1, self._flatten_blocks(alpha1_blocks))
        d2v_blocks = self._unfold(d2v_blocks)

        # Build output psi
        final_psi = np.zeros(self.get_psi_size(), dtype=np.complex128)

        # R sector
        # D3 couples the sectors in both directions. Zeroing R1 above only
        # suppresses R -> pair; also suppress the pair -> R contraction.
        if not self.ignore_v3:
            final_psi[:self.n_bands] = f_pert

        # a'/b' sectors
        chi_minus_list = self.get_chi_minus_q()
        chi_plus_list = self.get_chi_plus_q()

        for pair_idx in range(len(self.unique_pairs)):
            d2v_block = d2v_blocks[pair_idx]
            pert_a = np.sqrt(-0.5 * chi_minus_list[pair_idx]) * d2v_block
            pert_b = -np.sqrt(+0.5 * chi_plus_list[pair_idx]) * d2v_block
            self.set_block_in_psi(pair_idx, pert_a, 'a', final_psi)
            self.set_block_in_psi(pair_idx, pert_b, 'b', final_psi)

        return final_psi

    def _call_julia_qspace(self, R1, alpha1_flat):
        """Ensemble averages of the anharmonic forces on the ensemble mesh.

        Replicated ensemble: the (config, sym) pairs are split over the MPI
        ranks as in DynamicalLanczos.apply_anharmonic_FT. Distributed
        ensemble: each rank averages its own configurations; Julia returns
        partial_k / (n_syms * N_eff_k), so multiplying by the local N_eff_k,
        summing over ranks and dividing by the global N_eff gives the
        correctly weighted average for unequal loads and weights.

        Returns
        -------
        f_pert : ndarray(n_bands,), complex128
        d2v_blocks : list of ndarray(n_bands, n_bands), complex128
            One block per unique pair of the ensemble mesh.
        """
        jl = JuliaExt.get_main()
        w_q, valid_modes_q, pairs, q_pair_map, iq_pert = self._ensemble_mesh()
        pairs_jl = np.array(pairs, dtype=np.int32) + 1  # 1-indexed
        q_pair_map_jl = np.array(q_pair_map, dtype=np.int32) + 1
        valid_jl = np.array(valid_modes_q, dtype=np.bool_)

        def average(rho, start, stop):
            return jl.get_perturb_averages_qspace(
                self.X_q, self.Y_q, w_q, rho, R1, alpha1_flat,
                float(self.T), bool(not self.ignore_v4),
                int(iq_pert) + 1, q_pair_map_jl, pairs_jl,
                int(start), int(stop), valid_jl)

        if not self._distributed:
            n_total = self.n_syms_qspace * self.N
            n_processors = Parallel.GetNProc()
            count = n_total // n_processors
            remainder = n_total % n_processors
            indices = []
            for rank in range(n_processors):
                if rank < remainder:
                    start = np.int64(rank * (count + 1))
                    stop = np.int64(start + count + 1)
                else:
                    start = np.int64(rank * count + remainder)
                    stop = np.int64(start + count)
                indices.append([start + 1, stop])  # 1-indexed for Julia
            combined = Parallel.GoParallel(
                lambda start_end: average(self.rho, *start_end), indices, "+")
        else:
            if not __MPI4PY__:
                raise RuntimeError(
                    "Distributed mode requires MPI (mpi4py). "
                    "Use load_distributed_tdscha with MPI or disable distribution."
                )
            comm = mpi4py.MPI.COMM_WORLD
            nb = self.n_bands
            if self.N == 0:
                # A rank without configurations still joins the reduction.
                local = np.zeros(nb + len(pairs) * nb * nb, dtype=np.complex128)
            else:
                local = average(self.rho[:self.N], 1, self.n_syms_qspace * self.N)
                if self.N_eff > 0:
                    local = local * self.N_eff
            combined = np.zeros_like(local)
            comm.Allreduce(np.ascontiguousarray(local), combined,
                           op=mpi4py.MPI.SUM)
            if self._N_eff_global > 0:
                combined = combined / self._N_eff_global

        return (combined[:self.n_bands],
                self._unflatten_blocks(combined[self.n_bands:]))

    # ====================================================================
    # Step 5+6: Combined L application (override apply_full_L)
    # ====================================================================
    def apply_full_L(self, target=None, force_t_0=False, force_FT=True,
                     transpose=False, fast_lanczos=True):
        """Apply the full L operator in q-space.

        Parameters
        ----------
        target : ndarray or None
            If provided, copy into self.psi first.
        transpose : bool
            Not used for Hermitian Lanczos.

        Returns
        -------
        ndarray(psi_size,), complex128
        """
        if target is not None:
            self.psi = target.copy()

        result = self.apply_L1_FT(transpose=transpose)
        result += self.apply_anharmonic_FT(transpose=transpose)

        return result

    # ====================================================================
    # Step 7: Hermitian Lanczos (run_FT override)
    # ====================================================================
    def run_FT(self, n_iter, save_dir=None, save_each=5, verbose=True,
               n_rep_orth=0, n_ortho=10, flush_output=True, debug=False,
               prefix="LANCZOS", run_simm=None, optimized=False,
               reorthogonalize=False):
        """Run the Hermitian Lanczos algorithm for q-space.

        This is the same structure as the parent run_FT but with:
        1. Forced run_simm = True (Hermitian)
        2. Hermitian dot products: psi.conj().dot(psi * mask).real
        3. Complex128 psi
        4. Real coefficients (guaranteed by Hermitian L)
        """
        # Before anything else: a NumPy that corrupts the recursion must stop
        # the run here, not after symmetrization has already been done.
        check_numpy_version()

        self.verbose = verbose

        if not self.initialized:
            if verbose:
                print('Not initialized. Now we symmetrize\n')
            self.prepare_symmetrization()

        ERROR_MSG = """
Error, you must initialize a perturbation to start the Lanczos.
Use prepare_mode_q or prepare_perturbation_q before calling run_FT.
"""
        if self.psi is None:
            raise ValueError(ERROR_MSG)

        mask_dot = self.mask_dot_wigner(debug)

        def metric_dot(left, right):
            """Hermitian product without allowing ufunc buffer reuse."""
            weighted_right = np.empty_like(right)
            np.multiply(right, mask_dot, out=weighted_right)
            return np.vdot(left, weighted_right)

        psi_norm = np.real(metric_dot(self.psi, self.psi))
        if np.isnan(psi_norm) or psi_norm == 0:
            raise ValueError(ERROR_MSG)

        # Force symmetric Lanczos
        run_simm = True

        if Parallel.am_i_the_master():
            if save_dir is not None:
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)

        if verbose:
            print('Running the Hermitian Lanczos in q-space')
            print()

        # Get current step
        i_step = len(self.a_coeffs)

        # `optimized` keeps only the tail of the Krylov basis.  That is exact
        # for the bare three-term recurrence, but silently wrong for anything
        # that re-reads older vectors, so refuse those combinations rather
        # than quietly changing the result.
        if optimized:
            if reorthogonalize:
                raise ValueError(
                    "optimized=True keeps only the last %d Krylov vectors, "
                    "while reorthogonalize=True re-orthogonalizes against the "
                    "whole basis. Use one or the other."
                    % _KEEP_BASIS_OPTIMIZED)
            if n_rep_orth > 0 and (not n_ortho
                                   or n_ortho > _KEEP_BASIS_OPTIMIZED):
                raise ValueError(
                    "optimized=True keeps only the last %d Krylov vectors, "
                    "but n_rep_orth=%d requests re-orthogonalization against "
                    "%s of them."
                    % (_KEEP_BASIS_OPTIMIZED, n_rep_orth,
                       "all" if not n_ortho else str(n_ortho)))

        # A basis that was truncated by a previous optimized run cannot be
        # reorthogonalized against: len(basis) < i_step + 1 is the signature.
        if reorthogonalize and i_step > 0 and len(self.basis_Q) < i_step + 1:
            raise ValueError(
                "Cannot continue with reorthogonalize=True: the stored Krylov "
                "basis holds %d vectors but %d steps were run, so it was "
                "truncated by an earlier optimized=True run and the older "
                "vectors are gone." % (len(self.basis_Q), i_step))

        if verbose:
            header = """
<=====================================>
|                                     |
|     Q-SPACE LANCZOS ALGORITHM       |
|                                     |
<=====================================>

Starting the algorithm.
Starting from step %d
""" % i_step
            print(header)

        # Initialize
        if i_step == 0:
            self.basis_Q = []
            self.basis_P = []
            self.s_norm = []
            norm = np.sqrt(np.real(metric_dot(self.psi, self.psi)))
            first_vector = self.psi / norm
            self.basis_Q.append(first_vector)
            self.basis_P.append(first_vector)
            self.s_norm.append(1)
        else:
            if verbose:
                print('Restarting the Lanczos')
            self.basis_Q = list(self.basis_Q)
            self.basis_P = list(self.basis_P)
            self.s_norm = list(self.s_norm)
            self.a_coeffs = list(self.a_coeffs)
            self.b_coeffs = list(self.b_coeffs)
            self.c_coeffs = list(self.c_coeffs)

        psi_q = self.basis_Q[-1]
        psi_p = self.basis_P[-1]

        next_converged = False
        converged = False

        for i in range(i_step, i_step + n_iter):
            if verbose:
                print("\n ===== NEW STEP %d =====\n" % (i + 1))
                if flush_output:
                    sys.stdout.flush()

            # Apply L (Hermitian => p_L = L_q)
            t1 = time.time()
            L_q = self.apply_full_L(psi_q)
            p_L = np.copy(L_q)
            t2 = time.time()

            # p normalization
            c_old = 1
            if len(self.c_coeffs) > 0:
                c_old = self.c_coeffs[-1]
            p_norm = self.s_norm[-1] / c_old

            # a coefficient (real for Hermitian L)
            a_coeff = np.real(metric_dot(psi_p, L_q)) * p_norm

            if np.isnan(a_coeff):
                raise ValueError("Invalid value in Lanczos. Check frequencies/initialization.")

            # Residuals
            rk = L_q - a_coeff * psi_q
            if len(self.basis_Q) > 1:
                rk -= self.c_coeffs[-1] * self.basis_Q[-2]

            sk = p_L - a_coeff * psi_p
            if len(self.basis_P) > 1:
                old_p_norm = self.s_norm[-2]
                if len(self.c_coeffs) >= 2:
                    old_p_norm = self.s_norm[-2] / self.c_coeffs[-2]
                sk -= self.b_coeffs[-1] * self.basis_P[-2] * (old_p_norm / p_norm)

            # s_norm
            s_norm = np.sqrt(np.real(metric_dot(sk, sk)))
            sk_tilde = sk / s_norm
            s_norm *= p_norm

            # b and c coefficients (real, should be equal for Hermitian L)
            b_coeff = np.sqrt(np.real(metric_dot(rk, rk)))
            c_coeff = np.real(metric_dot(
                sk_tilde, rk / b_coeff)) * s_norm

            self.a_coeffs.append(a_coeff)

            if np.abs(b_coeff) < __EPSILON__ or next_converged:
                if verbose:
                    print("Converged (b = {})".format(b_coeff))
                converged = True
                break
            if np.abs(c_coeff) < __EPSILON__:
                if verbose:
                    print("Converged (c = {})".format(c_coeff))
                converged = True
                break

            psi_q = rk / b_coeff
            psi_p = sk_tilde.copy()

            # Gram-Schmidt reorthogonalization
            if reorthogonalize:
                new_q = psi_q.copy()

                for j in range(len(self.basis_Q)):
                    coeff = np.real(metric_dot(self.basis_Q[j], new_q))
                    new_q -= coeff * self.basis_Q[j]

                normq = np.sqrt(np.real(metric_dot(new_q, new_q)))
                if normq < __EPSILON__:
                    next_converged = True
                new_q /= normq

                # Hermitian L: P = Q, s_norm = c_coeff (since <P,Q> = <Q,Q> = 1)
                new_p = new_q.copy()
                s_norm = c_coeff
            else:
                # Existing biconjugate GS (for backward compatibility)
                new_q = psi_q.copy()
                new_p = psi_p.copy()

                for k_orth in range(n_rep_orth):
                    start = max(0, len(self.basis_P) - (n_ortho or len(self.basis_P)))

                    for j in range(start, len(self.basis_P)):
                        coeff1 = np.real(metric_dot(self.basis_P[j], new_q))
                        coeff2 = np.real(metric_dot(self.basis_Q[j], new_p))
                        new_q -= coeff1 * self.basis_P[j]
                        new_p -= coeff2 * self.basis_Q[j]

                    normq = np.sqrt(np.real(metric_dot(new_q, new_q)))
                    if normq < __EPSILON__:
                        next_converged = True
                    new_q /= normq

                    normp = np.real(metric_dot(new_p, new_p))
                    if np.abs(normp) < __EPSILON__:
                        next_converged = True
                    new_p /= normp

                    s_norm = c_coeff / np.real(metric_dot(new_p, new_q))

            if not converged:
                self.basis_Q.append(new_q)
                self.basis_P.append(new_p)
                psi_q = new_q.copy()
                psi_p = new_p.copy()

                self.b_coeffs.append(b_coeff)
                self.c_coeffs.append(c_coeff)
                self.s_norm.append(s_norm)

                # Drop the Krylov vectors that will never be read again.
                # Without reorthogonalization the recurrence only touches
                # [-1] and [-2], so retaining _KEEP_BASIS_OPTIMIZED vectors
                # leaves the coefficients bit-identical while the memory
                # stops growing with the step count -- the difference between
                # 25 MB and 10 GB per rank on a 12^3 fine mesh.  The
                # compatibility of `optimized` with the reorthogonalization
                # options was checked once before the loop.
                if optimized:
                    while len(self.basis_Q) > _KEEP_BASIS_OPTIMIZED:
                        self.basis_Q.pop(0)
                    while len(self.basis_P) > _KEEP_BASIS_OPTIMIZED:
                        self.basis_P.pop(0)
                    while len(self.s_norm) > _KEEP_BASIS_OPTIMIZED:
                        self.s_norm.pop(0)

            if verbose:
                print("Time for L application: %d s" % (t2 - t1))
                print("a_%d = %.8e" % (i, self.a_coeffs[-1]))
                print("b_%d = %.8e" % (i, self.b_coeffs[-1]))
                print("c_%d = %.8e" % (i, self.c_coeffs[-1]))
                print("|b-c| = %.8e" % np.abs(self.b_coeffs[-1] - self.c_coeffs[-1]))

            if save_dir is not None:
                if (i + 1) % save_each == 0:
                    self.save_status("%s/%s_STEP%d" % (save_dir, prefix, i + 1))

            if verbose:
                print("Lanczos step %d completed." % (i + 1))

        if converged and verbose:
            print("   last a coeff = {}".format(self.a_coeffs[-1]))

    # ====================================================================
    # Step 8: Perturbation setup
    # ====================================================================
    def prepare_mode_q(self, iq, band_index):
        """Prepare perturbation for mode (q, nu).

        Parameters
        ----------
        iq : int
            Index of the q-point.
        band_index : int
            Band index (0-based).
        """
        if band_index < 0 or band_index >= self.n_bands:
            raise ValueError("Invalid band index for perturbation: {}".format(band_index))

        self.build_q_pair_map(iq)
        self.reset_q()
        self.psi[band_index] = 1.0 + 0j
        self.perturbation_modulus = 1.0

    def prepare_ir(self, effective_charges = None, pol_vec = np.array([1.0, 0.0, 0.0])):
        """
        PREPARE LANCZOS FOR INFRARED SPECTRUM COMPUTATION
        =================================================

        In this subroutine we prepare the lanczos algorithm for the computation of the
        infrared spectrum signal.

        Parameters
        ----------
            effective_charges : ndarray(size = (n_atoms, 3, 3), dtype = np.double)
                The effective charges. Indices are: Number of atoms in the unit cell,
                electric field component, atomic coordinate. If None, the effective charges
                contained in the dynamical matrix will be considered.
            pol_vec : ndarray(size = 3)
                The polarization vector of the light.
        """

        ec = self.dyn.effective_charges
        if not effective_charges is None:
            ec = effective_charges

        assert not ec is None, "Error, no effective charge found. Cannot initialize IR responce"

        z_eff = np.einsum("abc, b", ec, pol_vec)

        # Get the gamma effective charge
        # FIX: remove double mass scaling and add supercell factor
        n_cell = np.prod(self.dyn.GetSupercell())
        new_zeff = z_eff.ravel() * np.sqrt(n_cell)

        # This is a Gamma perturbation
        self.prepare_perturbation_q(0, new_zeff)

    def prepare_raman(self, pol_vec_in=np.array([1.0, 0.0, 0.0]), pol_vec_out=np.array([1.0, 0.0, 0.0]), 
                     mixed=False, pol_in_2=None, pol_out_2=None, unpolarized=None):
        """
        PREPARE LANCZOS FOR RAMAN SPECTRUM COMPUTATION
        ==============================================

        In this subroutine we prepare the lanczos algorithm for the computation of the
        Raman spectrum signal.

        Parameters
        ----------
            pol_vec_in : ndarray(size = 3)
                The polarization vector of the incoming light
            pol_vec_out : ndarray(size = 3)
                The polarization vector for the outcoming light
            mixed : bool
                If True, add another component of the Raman tensor
            pol_in_2 : ndarray(size = 3) or None
                Second incoming polarization if mixed=True
            pol_out_2 : ndarray(size = 3) or None  
                Second outcoming polarization if mixed=True
            unpolarized : int or None
                The perturbation for unpolarized raman (if different from None, overrides the behaviour
                of pol_vec_in and pol_vec_out). Indices goes from 0 to 6 (included).
                0 is alpha^2
                1 + 2 + 3 + 4 + 5 + 6 are beta^2
                alpha_0 = (xx + yy + zz)^2/9
                beta_1 = (xx -yy)^2 / 2
                beta_2 = (xx -zz)^2 / 2
                beta_3 = (yy -zz)^2 / 2
                beta_4 = 3xy^2
                beta_5 = 3xz^2
                beta_6 = 3yz^2

                The total unpolarized raman intensity is 45 alpha^2 + 7 beta^2
        """
        if mixed:
            print('Prepare Raman')
            print('Adding other component of the Raman tensor')

        raman_v = self._build_raman_vector(
            pol_vec_in=pol_vec_in, pol_vec_out=pol_vec_out, mixed=mixed,
            pol_in_2=pol_in_2, pol_out_2=pol_out_2,
            unpolarized=unpolarized, normalized=True)

        # A constant real-space perturbation is a Gamma vector whose
        # unit-cell amplitude is multiplied by sqrt(number of cells).
        n_cell = np.prod(self.dyn.GetSupercell())
        new_raman_v = raman_v.ravel() * np.sqrt(n_cell)
        self.prepare_perturbation_q(0, new_raman_v)

    def prepare_unpolarized_raman(self, index=0, debug=False):
        """
        PREPARE UNPOLARIZED RAMAN SIGNAL
        ================================
        
        The raman tensor is read from the dynamical matrix provided by the original ensemble.
        
        The perturbations are prepared according to the formula (see https://doi.org/10.1021/jp5125266)
        
        ..math:
        
            I_unpol = 45/9 (xx + yy + zz)^2
                      + 7/2 [(xx-yy)^2 + (xx-zz)^2 + (yy-zz)^2]
                      + 7 * 3 [(xy)^2 + (yz)^2 + (xz)^2]
        
        Note: This method prepares the raw components WITHOUT prefactors.
        Use get_prefactors_unpolarized_raman() to get the correct prefactors.
        """
        raman_v = self._build_raman_vector(
            unpolarized=index, normalized=False)
        n_cell = np.prod(self.dyn.GetSupercell())
            
        if debug:
            np.save(f'raman_v_{index}', raman_v)
        
        # Scale for Γ-point constant perturbation
        new_raman_v = raman_v.ravel() * np.sqrt(n_cell)
        
        # Convert in the polarization basis
        self.prepare_perturbation_q(0, new_raman_v)
            
        if debug:
            print(f'[NEW] Perturbation modulus with eq Raman tensors = {self.perturbation_modulus}')
        print()

    def prepare_perturbation_q(self, iq, vector, add=False):
        """Prepare perturbation at q from a real-space vector (3*n_at_uc,).

        Projects the vector onto q-space eigenmodes at iq.

        Parameters
        ----------
        iq : int
            Index of the q-point.
        vector : ndarray(3*n_at_uc,)
            Perturbation vector in Cartesian real space.
        add : bool
            If true, the perturbation is added on top of the one already setup.
            Calling add does not cause a reset of the Lanczos.
        """
        if not add:
            self.build_q_pair_map(iq)
            self.reset_q()
        
        m = np.tile(self.uci_structure.get_masses_array(), (3, 1)).T.ravel()
        v_scaled = vector / np.sqrt(m)
        R1 = np.conj(self.pols_q[:, :, iq]).T @ v_scaled  # (n_bands,) complex
        self.psi[:self.n_bands] += R1
        perturbation = self.psi[:self.n_bands]
        self.perturbation_modulus = np.real(
            np.conj(perturbation) @ perturbation)

    def reset_q(self):
        """Reset the Lanczos state for q-space."""
        n = self.get_psi_size()
        self.psi = np.zeros(n, dtype=np.complex128)

        self.eigvals = None
        self.eigvects = None

        self.a_coeffs = []
        self.b_coeffs = []
        self.c_coeffs = []
        self.krilov_basis = []
        self.basis_P = []
        self.basis_Q = []
        self.s_norm = []

    # ====================================================================
    # Step 11: Q-space symmetry matrix construction
    # ====================================================================
    def prepare_symmetrization(self, no_sym=False, verbose=True, symmetries=None):
        """Build q-space symmetry matrices and cache them in Julia.

        Overrides the parent to build sparse complex symmetry matrices
        in the q-space mode basis.

        Uses spglib on the unit cell (not supercell) to get correct
        fractional-coordinate rotations and translations, then converts
        to Cartesian for the representation matrices.
        """
        self.initialized = True

        if no_sym:
            # Identity only
            self.n_syms_qspace = 1
            n_total = self.n_q * self.n_bands
            # Build identity sparse matrix
            jl = JuliaExt.get_main()
            jl.eval("""
            function init_identity_qspace(n_total::Int64)
                I_sparse = SparseArrays.sparse(
                    Int32.(1:n_total), Int32.(1:n_total),
                    ComplexF64.(ones(n_total)), n_total, n_total)
                _cached_qspace_symmetries[] = [I_sparse]
                return nothing
            end
            """)
            jl.init_identity_qspace(int(n_total))
            return

        if not __SPGLIB__:
            raise ImportError("spglib required for symmetrization")

        # Get symmetries from the UNIT CELL directly via spglib.
        # spglib returns rotations and translations in fractional
        # (crystal) coordinates. We convert rotations to Cartesian via
        # R_cart = M @ R_frac @ M^{-1} where M = unit_cell.T.
        spg_data = spglib.get_symmetry(self.uci_structure.get_spglib_cell())
        rot_frac_all = spg_data['rotations']   # (n_sym, 3, 3) integer
        trans_frac_all = spg_data['translations']  # (n_sym, 3) fractional

        M = self.uci_structure.unit_cell.T       # columns = lattice vectors
        Minv = np.linalg.inv(M)

        # Extract unique point-group rotations (keep first occurrence)
        unique_pg = {}
        for i in range(len(rot_frac_all)):
            key = rot_frac_all[i].tobytes()
            if key not in unique_pg:
                unique_pg[key] = i
        pg_indices = list(unique_pg.values())

        if verbose:
            print("Q-space: {} PG symmetries from {} total unit cell symmetries".format(
                len(pg_indices), len(rot_frac_all)))

        self._build_qspace_symmetries(
            rot_frac_all, trans_frac_all, pg_indices, M, Minv,
            verbose=verbose)

    @staticmethod
    def _get_atom_perm(structure, R_cart, t_cart, M, Minv, tol=0.1):
        """Find atom permutation under symmetry {R|t}.

        Returns irt such that R @ tau[kappa] + t ≡ tau[irt[kappa]] mod lattice.
        """
        nat = structure.N_atoms
        irt = np.full(nat, -1, dtype=int)
        for kappa in range(nat):
            tau = structure.coords[kappa]
            mapped = R_cart @ tau + t_cart
            for kp in range(nat):
                diff = mapped - structure.coords[kp]
                diff_frac = Minv @ diff
                diff_frac -= np.round(diff_frac)
                if np.linalg.norm(M @ diff_frac) < tol:
                    irt[kappa] = kp
                    break
        if np.any(irt < 0) or len(np.unique(irt)) != nat:
            raise ValueError(
                "A symmetry operation does not map the atoms onto themselves "
                "within tol={} A (irt={}): the structure is distorted away "
                "from the detected symmetry group, or two atoms fall within "
                "the matching tolerance. Refusing to build a wrong "
                "symmetrization matrix.".format(tol, irt))
        return irt

    def _build_qspace_symmetries(self, rot_frac_all, trans_frac_all,
                                  pg_indices, M, Minv, verbose=True):
        """Build sparse complex symmetry matrices for q-space modes.

        For each PG symmetry {R|t}:
          - Maps q -> Rq (permutes q-points)
          - Rotates bands within each q-block via
            D_{nu',nu}(iq'<-iq) = conj(pols_q[:,nu',iq']).T @ P_uc(q') @ pols_q[:,nu,iq]
          - P_uc includes Cartesian rotation, atom permutation, and Bloch phase:
            P_uc[3*kp:3*kp+3, 3*k:3*k+3] = exp(-2*pi*i * q' . L_k) * R_cart
            where L_k = R_cart @ tau_k + t_cart - tau_kp is a lattice vector.
        """
        jl = JuliaExt.get_main()

        nat_uc = self.uci_structure.N_atoms
        bg = self.uci_structure.get_reciprocal_vectors() / (2 * np.pi)
        n_total = self.n_q * self.n_bands
        nb = self.n_bands

        # Build all sparse matrices in Python, then pass to Julia
        all_rows = []
        all_cols = []
        all_vals = []
        n_skipped_syms = 0

        for i_sym_idx in pg_indices:
            R_frac = rot_frac_all[i_sym_idx].astype(float)
            t_frac = trans_frac_all[i_sym_idx]

            # Convert rotation and translation to Cartesian
            R_cart = M @ R_frac @ Minv
            t_cart = M @ t_frac

            # Map all q points first: a point-group operation of the unit
            # cell need not preserve an anisotropic q grid (e.g. C4 on a
            # 2x2x4 supercell). The preserving operations form a subgroup,
            # so averaging over them alone is still a valid projector:
            # skip the others instead of crashing.
            try:
                iq_prime_map = [
                    find_q_index(R_cart @ self.q_points[jq], self.q_points, bg)
                    for jq in range(self.n_q)]
            except ValueError:
                n_skipped_syms += 1
                continue

            # Get atom permutation
            irt = self._get_atom_perm(
                self.uci_structure, R_cart, t_cart, M, Minv)

            rows, cols, vals = [], [], []

            for iq in range(self.n_q):
                q = self.q_points[iq]

                # iq' matching R q (precomputed above)
                iq_prime = iq_prime_map[iq]
                q_prime = self.q_points[iq_prime]

                # Build P_uc with Bloch phase factor
                P_uc = np.zeros((3 * nat_uc, 3 * nat_uc), dtype=np.complex128)
                for kappa in range(nat_uc):
                    kp = irt[kappa]
                    tau_k = self.uci_structure.coords[kappa]
                    tau_kp = self.uci_structure.coords[kp]
                    # L is the lattice vector: R@tau + t - tau'
                    L = R_cart @ tau_k + t_cart - tau_kp
                    phase = np.exp(-2j * np.pi * q_prime @ L)
                    P_uc[3 * kp:3 * kp + 3,
                         3 * kappa:3 * kappa + 3] = phase * R_cart

                # D block: representation matrix in eigenvector basis
                D = np.conj(self.pols_q[:, :, iq_prime]).T @ P_uc @ self.pols_q[:, :, iq]

                # Add to sparse entries
                for nu1 in range(nb):
                    for nu2 in range(nb):
                        if abs(D[nu1, nu2]) > 1e-12:
                            rows.append(iq_prime * nb + nu1)
                            cols.append(iq * nb + nu2)
                            vals.append(D[nu1, nu2])

            all_rows.append(np.array(rows, dtype=np.int32))
            all_cols.append(np.array(cols, dtype=np.int32))
            all_vals.append(np.array(vals, dtype=np.complex128))

        n_syms = len(all_rows)
        self.n_syms_qspace = n_syms
        if n_skipped_syms > 0:
            warnings.warn(
                "{} point-group operations do not preserve the q grid and "
                "were excluded from the q-space symmetrization (subgroup of "
                "{} operations kept).".format(n_skipped_syms, n_syms))
        if n_syms == 0:
            raise ValueError(
                "No point-group operation preserves the q grid: cannot "
                "build the q-space symmetrization. Use no_sym=True or fix "
                "the q grid.")

        # Pass to Julia for caching (convert to 1-indexed)
        for i in range(n_syms):
            all_rows[i] += 1
            all_cols[i] += 1

        jl.eval("""
        function init_sparse_symmetries_qspace(
            all_rows::Vector{Vector{Int32}},
            all_cols::Vector{Vector{Int32}},
            all_vals::Vector{Vector{ComplexF64}},
            n_total::Int64
        )
            n_syms = length(all_rows)
            mats = Vector{SparseMatrixCSC{ComplexF64,Int32}}(undef, n_syms)
            for i in 1:n_syms
                mats[i] = sparse(
                    all_rows[i], all_cols[i], all_vals[i], n_total, n_total)
            end
            _cached_qspace_symmetries[] = mats
            return nothing
        end
        """)

        jl.init_sparse_symmetries_qspace(
            all_rows, all_cols, all_vals, int(n_total))

        if verbose:
            print("Q-space symmetry matrices ({} x {}), {} symmetries cached in Julia".format(
                n_total, n_total, n_syms))

    # Override init to use q-space symmetrization
    def init(self, use_symmetries=True):
        """Initialize the q-space Lanczos calculation."""
        self.prepare_symmetrization(no_sym=not use_symmetries)
        self.initialized = True


# =============================================================================
# Distributed Configuration Loading
# =============================================================================

def _distributed_slice(rank, n_procs, N_global):
    """Contiguous [start, end) block of configurations owned by ``rank``."""
    per_proc = N_global // n_procs
    remainder = N_global % n_procs
    if rank < remainder:
        start = rank * (per_proc + 1)
        end = start + per_proc + 1
    else:
        start = rank * per_proc + remainder
        end = start + per_proc
    return start, end


def _load_distributed_build_everywhere(cls, data_dir, population_id, dyn, T,
                                       lo_to_split=None, use_symmetries=True,
                                       n_configs=None, final_dyn=None,
                                       final_T=None, **kwargs):
    """Distribute the configurations by building on every rank, then slicing.

    The alternative strategy to the master-builds-and-scatters path, and the
    only one that works when the constructor itself performs MPI collectives.
    ``QSpaceAtomFourierLanczos`` is such a case: harmonic interpolation calls
    ``ForceTensor.Apply_ASR`` and then ``CC.Settings.broadcast``. If only the
    master ran that, it would block inside the ASR broadcast while every other
    rank sat in the metadata ``bcast`` -- two different collectives, i.e. a
    deadlock (confirmed by stack dump before this path existed).

    Here every rank performs the identical construction, so all collectives are
    matched, and only afterwards does each rank drop the configurations it does
    not own.  Building redundantly also removes the gauge question entirely:
    the ranks are not compared, they run the same deterministic code on the
    same input.

    The ensemble is replicated only *during* construction; what matters for a
    long run is the steady state, where each rank keeps N/n_procs columns of
    X_q/Y_q -- the arrays that dominate the footprint.
    """
    rank = Parallel.get_rank() if hasattr(Parallel, "get_rank") else \
        mpi4py.MPI.COMM_WORLD.Get_rank()
    n_procs = Parallel.GetNProc()

    ensemble = sscha.Ensemble.Ensemble(dyn, T)
    if n_configs is not None:
        ensemble.load_bin(data_dir, population_id, n_configs=n_configs)
    else:
        ensemble.load_bin(data_dir, population_id)
    if final_dyn is not None:
        ensemble.update_weights(final_dyn,
                                final_T if final_T is not None else T)

    qlanc = cls(ensemble, lo_to_split=lo_to_split, **kwargs)
    qlanc.init(use_symmetries=use_symmetries)
    del ensemble

    N_global = qlanc.N
    N_eff_global = float(np.sum(qlanc.rho))

    start, end = _distributed_slice(rank, n_procs, N_global)
    qlanc.X_q = qlanc.X_q[:, start:end, :].copy()
    qlanc.Y_q = qlanc.Y_q[:, start:end, :].copy()
    qlanc.rho = qlanc.rho[start:end].copy()

    qlanc._distributed = True
    qlanc._N_global = N_global
    qlanc._N_eff_global = N_eff_global
    qlanc._N_local = end - start
    qlanc.N = end - start
    # float, not int: Julia normalizes by the exact sum(rho) of this slice.
    qlanc.N_eff = float(np.sum(qlanc.rho))

    if getattr(qlanc, "X", None) is not None:
        qlanc.X = None
    if getattr(qlanc, "Y", None) is not None:
        qlanc.Y = None

    return qlanc


def load_distributed_tdscha(data_dir, population_id, dyn, T, lo_to_split=None,
                           use_symmetries=True, n_configs=None,
                           final_dyn=None, final_T=None, fourier_weights=True,
                           lanczos_class=None, build_on_all_ranks=False,
                           **kwargs):
    """Load QSpaceLanczos with distributed configurations across MPI ranks.

    Loads the ensemble on master rank only, then distributes configuration data
    across all ranks. Each process stores only N/n_procs configs instead of all N.
    This avoids having the full ensemble replicated in memory on all ranks.

    Parameters
    ----------
    data_dir : str
        Directory containing the ensemble data files.
    population_id : int
        Population ID of the ensemble to load.
    dyn : CC.Phonons.Phonons
        Dynamical matrix object (used to create the ensemble).
    T : float
        Temperature in Kelvin.
    lo_to_split : str, ndarray, or None
        LO-TO splitting mode.
    use_symmetries : bool
        If True, use q-space symmetries.
    n_configs : int or None
        Number of configs to load. If None, loads all available.
    final_dyn : CC.Phonons.Phonons, optional
        Final dynamical matrix from the SSCHA calculation. If provided,
        the ensemble weights are updated using update_weights(final_dyn, final_T).
        This is recommended for production calculations where the ensemble
        was generated with a preliminary dynamical matrix.
    final_T : float, optional
        Temperature for weight updates. Defaults to T if not specified.
        Use this if the final temperature differs from the ensemble temperature.
    fourier_weights : bool
        If True (default), build the ensemble in the opt-in light mode
        (Ensemble(..., qspace_light=True): the (3N,3N) supercell polarization
        vectors are never materialized) and route the final_dyn weight update
        through the memory-clean q-space update_weights_fourier, when the
        Julia Fourier backend is available; otherwise fall back to a standard
        ensemble + real-space update_weights. Set False to force the legacy
        behavior exactly (standard ensemble, real-space update, exact bitwise
        legacy rho, dense Upsilon transient). Direct (non-loader) usage of the
        light pipeline: Ensemble(dyn, T, qspace_light=True) +
        update_weights_fourier + QSpaceHessian/QSpaceLanczos.
    lanczos_class : type, optional
        The QSpaceLanczos subclass to build. Defaults to QSpaceLanczos. Pass
        ``QSpaceAtomFourierLanczos`` (or use
        ``QSpaceAtomFourier.load_distributed_atom_fourier_tdscha``) to
        distribute an *interpolated* calculation; the subclass declares the
        extra state to broadcast through ``_DISTRIBUTED_EXTRA_ATTRS``.
    **kwargs
        Additional arguments passed to the Lanczos class (e.g. ``fine_mesh``
        and ``ignore_effective_charges`` for interpolation).

    Returns
    -------
    QSpaceLanczos
        QSpaceLanczos with distributed configs. Each rank has N_local = N/n_procs configs.
        With n_procs=1, rank 0 holds all configs (N_local = N).

    Usage
    -----
    mpirun -np 8 python your_script.py

    Flow:
    - Rank 0: loads ensemble, optionally updates weights, creates QSpaceLanczos,
              broadcasts metadata, sends slices
    - Ranks 1..n-1: receive metadata, build bare QSpaceLanczos, receive slices
    - All: have only their local slice, _distributed=True
    """
    comm = mpi4py.MPI.COMM_WORLD
    rank = comm.Get_rank()
    n_procs = Parallel.GetNProc()

    # Decide before touching the disk. Whatever fourier_weights says, the
    # QSpaceLanczos built at the end of this function needs the q-space cache
    # API on the ensemble: without it _bloch_transform_ensemble raises, and it
    # raises *after* load_bin and a real-space update_weights have already
    # spent minutes and a dense Upsilon transient. Failing here keeps the error
    # cheap and says what to install. The deprecated private name is accepted
    # so that a python-sscha checkout predating the public rename still works.
    if not _ensemble_has_qspace_cache_api(sscha.Ensemble.Ensemble):
        raise AttributeError(
            "This python-sscha does not expose the q-space cache API "
            "(refresh_qspace_caches_from_real_space): the q-space Lanczos "
            "cannot be built from any ensemble it produces. Install the "
            "q-space python-sscha.")

    cls = QSpaceLanczos if lanczos_class is None else lanczos_class

    if build_on_all_ranks:
        return _load_distributed_build_everywhere(
            cls, data_dir, population_id, dyn, T, lo_to_split=lo_to_split,
            use_symmetries=use_symmetries, n_configs=n_configs,
            final_dyn=final_dyn, final_T=final_T, **kwargs)

    if Parallel.am_i_the_master():
        # ========== MASTER (RANK 0) ==========
        # fourier_weights=True (default): the ensemble is built in the OPT-IN
        # light mode (Ensemble(..., qspace_light=True)): the (3N,3N) supercell
        # polarization vectors are never materialized (not even at
        # construction) and the final_dyn weight update goes through the
        # memory-clean q-space update_weights_fourier -- the whole load window
        # stays free of quadratic transients. The light rho is bitwise
        # identical to the standard fourier path and differs from the
        # real-space update only at floating-point noise (~1e-12 relative).
        # It requires the Julia Fourier backend; if that is unavailable we
        # warn and fall back to a standard ensemble + the real-space
        # update_weights (exact bitwise legacy rho, dense (3N,3N) transients).
        # Pass fourier_weights=False to force the legacy behavior exactly.
        # Two independent capabilities are needed, and __JULIA_EXT__ alone
        # covers neither reliably: upstream defines it as "juliacall is
        # importable", not "the runtime works", and it says nothing about
        # whether this python-sscha even accepts qspace_light. Probing the
        # constructor signature is what actually decides, and it is what keeps
        # this loader working against an unpatched python-sscha instead of
        # raising AttributeError from the frozen-attribute hook.
        has_light = _ensemble_supports_light()
        # qspace_light also needs the CellConstructor side: Ensemble.__setattr__
        # calls DiagonalizeSupercell(q_only=True) as soon as the flag is set, so
        # building a light ensemble against an unpatched CellConstructor raises
        # TypeError right there -- before __init__ of this class, hence before
        # its q_only fallback can do anything about it.
        use_fourier = fourier_weights and has_light and _CC_HAS_Q_ONLY and \
            bool(getattr(sscha.Ensemble, "__JULIA_EXT__", False))
        if fourier_weights and not use_fourier:
            if not has_light:
                warnings.warn(
                    "fourier_weights=True requested but this python-sscha has "
                    "no Ensemble(qspace_light=...): falling back to a standard "
                    "ensemble and the real-space update_weights (dense Upsilon "
                    "transient). Install the q-space python-sscha for the "
                    "linear-memory path.")
            elif not _CC_HAS_Q_ONLY:
                warnings.warn(
                    "fourier_weights=True requested but this CellConstructor has "
                    "no DiagonalizeSupercell(q_only=True), so the light ensemble "
                    "cannot be built: falling back to a standard ensemble and the "
                    "real-space update_weights (dense Upsilon transient). Install "
                    "the q-space CellConstructor for the linear-memory path.")
            else:
                warnings.warn(
                    "fourier_weights=True requested but the Julia Fourier backend "
                    "is unavailable; falling back to a standard ensemble and the "
                    "real-space update_weights (dense Upsilon transient).")
        if use_fourier:
            ensemble = sscha.Ensemble.Ensemble(dyn, T, qspace_light=True)
        else:
            ensemble = sscha.Ensemble.Ensemble(dyn, T)
        if n_configs is not None:
            ensemble.load_bin(data_dir, population_id, n_configs=n_configs)
        else:
            ensemble.load_bin(data_dir, population_id)

        # Update weights if final_dyn is provided.
        if final_dyn is not None:
            T_for_update = final_T if final_T is not None else T
            if use_fourier:
                ensemble.update_weights_fourier(final_dyn, T_for_update)
            else:
                ensemble.update_weights(final_dyn, T_for_update)

        qlanc = cls(ensemble, lo_to_split=lo_to_split, **kwargs)
        qlanc.init(use_symmetries=use_symmetries)

        # Free ensemble - we only need QSpaceLanczos arrays
        del ensemble

        # Extract global info
        N_global = qlanc.N
        N_eff_global = qlanc.N_eff

        # Broadcast metadata (structure arrays, NO config data)
        metadata = {
            'T': qlanc.T, 'dyn': qlanc.dyn,
            'uci_structure': qlanc.uci_structure,
            'super_structure': qlanc.super_structure,
            'q_points': qlanc.q_points, 'n_q': qlanc.n_q,
            'n_bands': qlanc.n_bands, 'w_q': qlanc.w_q,
            'pols_q': qlanc.pols_q, 'valid_modes_q': qlanc.valid_modes_q,
            'm': qlanc.m,
            'ignore_v3': qlanc.ignore_v3, 'ignore_v4': qlanc.ignore_v4,
            'N_global': N_global, 'N_eff_global': N_eff_global,
            'n_syms_qspace': qlanc.n_syms_qspace,
            '_qspace_sym_data': qlanc._qspace_sym_data,
            '_qspace_sym_q_map': qlanc._qspace_sym_q_map,
            # The ensemble Bloch fields are NOT necessarily indexed by n_q:
            # the interpolated subclass keeps X_q/Y_q on the coarse mesh while
            # n_q counts the fine one. Send the real leading dimension so the
            # workers allocate receive buffers that match what is sent.
            'xq_nq': qlanc.X_q.shape[0],
        }
        # Whatever extra structure the subclass needs to be functional.
        for attr in cls._DISTRIBUTED_EXTRA_ATTRS:
            metadata[attr] = getattr(qlanc, attr, None)
        comm.bcast(metadata, root=0)

        # Barrier to ensure all ranks have received metadata before we start sending slices
        comm.barrier()

        # Distribute configs to other ranks
        configs_per_proc = N_global // n_procs
        remainder = N_global % n_procs

        for target in range(1, n_procs):
            if target < remainder:
                start = target * (configs_per_proc + 1)
                end = start + configs_per_proc + 1
            else:
                start = target * configs_per_proc + remainder
                end = start + configs_per_proc

            N_local = end - start
            comm.Send(np.array([N_local], dtype=np.int64), dest=target, tag=0)
            comm.Send(qlanc.X_q[:, start:end, :].copy(), dest=target, tag=1)
            comm.Send(qlanc.Y_q[:, start:end, :].copy(), dest=target, tag=2)
            comm.Send(qlanc.rho[start:end].copy(), dest=target, tag=3)

        # Master keeps its slice (rank 0)
        if remainder > 0:
            start, end = 0, configs_per_proc + 1
        else:
            start, end = 0, configs_per_proc

        N_local = end - start
        qlanc.X_q = qlanc.X_q[:, start:end, :].copy()
        qlanc.Y_q = qlanc.Y_q[:, start:end, :].copy()
        qlanc.rho = qlanc.rho[start:end].copy()

        # Set distributed state
        qlanc._distributed = True
        qlanc._N_global = N_global
        qlanc._N_eff_global = N_eff_global
        qlanc._N_local = N_local
        qlanc.N = N_local
        # NOTE: must stay a *float*. Julia normalises its result by
        # n_syms * sum(rho_local) (float); _call_julia_qspace_distributed
        # multiplies back by self.N_eff to undo exactly that division.
        # The cancellation is only exact if N_eff == float(sum(rho_local)),
        # so truncating to int silently corrupts the result whenever rho is
        # non-integer (i.e. after ensemble.update_weights).
        qlanc.N_eff = float(np.sum(qlanc.rho))

        # Free unused arrays
        if hasattr(qlanc, 'X') and qlanc.X is not None:
            qlanc.X = None
        if hasattr(qlanc, 'Y') and qlanc.Y is not None:
            qlanc.Y = None

        return qlanc

    else:
        # ========== OTHER RANKS ==========
        metadata = comm.bcast(None, root=0)

        # Barrier to ensure all ranks have received metadata before slices are sent
        comm.barrier()

        # Create bare Lanczos object and populate from metadata
        qlanc = cls(ensemble=None, lo_to_split=lo_to_split, **kwargs)
        qlanc.T = metadata['T']
        qlanc.dyn = metadata['dyn']
        qlanc.uci_structure = metadata['uci_structure']
        qlanc.super_structure = metadata['super_structure']
        qlanc.q_points = metadata['q_points']
        qlanc.n_q = metadata['n_q']
        qlanc.n_bands = metadata['n_bands']
        qlanc.w_q = metadata['w_q']
        qlanc.pols_q = metadata['pols_q']
        qlanc.valid_modes_q = metadata['valid_modes_q']
        qlanc.m = metadata['m']
        qlanc.ignore_v3 = metadata['ignore_v3']
        qlanc.ignore_v4 = metadata['ignore_v4']
        qlanc.n_syms_qspace = metadata['n_syms_qspace']
        qlanc._qspace_sym_data = metadata['_qspace_sym_data']
        qlanc._qspace_sym_q_map = metadata['_qspace_sym_q_map']
        for attr in cls._DISTRIBUTED_EXTRA_ATTRS:
            setattr(qlanc, attr, metadata[attr])

        # Receive local config slice
        N_local_arr = np.array([0], dtype=np.int64)
        comm.Recv(N_local_arr, source=0, tag=0)
        N_local = int(N_local_arr[0])

        xq_nq = metadata['xq_nq']
        qlanc.X_q = np.zeros((xq_nq, N_local, qlanc.n_bands), dtype=np.complex128)
        qlanc.Y_q = np.zeros((xq_nq, N_local, qlanc.n_bands), dtype=np.complex128)
        qlanc.rho = np.zeros(N_local, dtype=np.float64)

        comm.Recv(qlanc.X_q, source=0, tag=1)
        comm.Recv(qlanc.Y_q, source=0, tag=2)
        comm.Recv(qlanc.rho, source=0, tag=3)

        # Set distributed state
        qlanc._distributed = True
        qlanc._N_global = metadata['N_global']
        qlanc._N_eff_global = metadata['N_eff_global']
        qlanc._N_local = N_local
        qlanc.N = N_local
        # NOTE: must stay a *float*. Julia normalises its result by
        # n_syms * sum(rho_local) (float); _call_julia_qspace_distributed
        # multiplies back by self.N_eff to undo exactly that division.
        # The cancellation is only exact if N_eff == float(sum(rho_local)),
        # so truncating to int silently corrupts the result whenever rho is
        # non-integer (i.e. after ensemble.update_weights).
        qlanc.N_eff = float(np.sum(qlanc.rho))

        # Build Julia symmetry cache
        qlanc.prepare_symmetrization(no_sym=not use_symmetries)
        qlanc.initialized = True

        return qlanc
