# -*- coding: utf-8 -*-

"""
TDSCHA - Time Dependent Self-Consistent Harmonic Approximation
"""

import os as _os

# Keep in step with meson.build and pyproject.toml.
__version__ = "1.7.0"


def _minor(version):
    """(major, minor) of a version string such as '1.7.0' or '1.7.0.dev1'."""
    parts = str(version).split(".")
    return int(parts[0]), int("".join(c for c in parts[1] if c.isdigit()) or 0)


def _check_sscha_version():
    """
    Refuse to run against a python-sscha of a different minor release.

    tdscha and python-sscha (and, through python-sscha, CellConstructor) are
    released together and only tested when their major.minor versions match:
    tdscha relies on the q-space ensemble API of the matching python-sscha.
    Importing sscha also checks CellConstructor. Set the environment variable
    SSCHA_SKIP_VERSION_CHECK=1 to bypass the checks (development only).
    """
    import sscha
    if _os.environ.get("SSCHA_SKIP_VERSION_CHECK", "0") not in ("", "0"):
        return
    sscha_version = getattr(sscha, "__version__", None)
    if sscha_version is None:
        try:
            from importlib.metadata import version
            sscha_version = version("python-sscha")
        except Exception:
            # Not installed as a distribution and too old to carry
            # __version__ (it predates 1.7): it cannot match.
            sscha_version = "unknown (older than 1.7)"
    try:
        matches = _minor(sscha_version) == _minor(__version__)
    except ValueError:
        matches = False
    if not matches:
        raise ImportError(
            "tdscha {} requires python-sscha {}.{}.x, but python-sscha {} is "
            "installed. Install matching releases, e.g. pip install "
            "'python-sscha=={}.{}.*' (set SSCHA_SKIP_VERSION_CHECK=1 to "
            "bypass this check)."
            .format(__version__, *_minor(__version__), sscha_version,
                    *_minor(__version__)))


_check_sscha_version()

from tdscha import DynamicalLanczos
from tdscha import QSpaceLanczos
from tdscha import QSpaceKPM
from tdscha import QSpaceHessian
from tdscha import QSpaceInterpolation
from tdscha import QSpaceAtomFourier
from tdscha import cli

__all__ = ["DynamicalLanczos", "QSpaceLanczos", "QSpaceKPM", "QSpaceHessian",
           "QSpaceInterpolation", "QSpaceAtomFourier", "cli"]
