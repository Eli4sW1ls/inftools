"""Import the sister package tistools without picking up an empty shadow of it.

tistools is an editable install (tistools -> APPTIS/tistools/lib) resolved by
a meta-path finder that only runs after the regular sys.path search. Any
sys.path entry that holds a ``tistools/`` directory without ``__init__.py``
(for example the APPTIS root, or ``inftools/inftools`` which contains
``inftools/tistools``) is found first and imported as an empty namespace
package. Hide those entries while importing; once tistools is in
``sys.modules`` every later ``import tistools`` reuses it.
"""

import os
import sys


def _shadows_tistools(path):
    d = os.path.join(path or os.getcwd(), "tistools")
    return os.path.isdir(d) and not os.path.isfile(os.path.join(d, "__init__.py"))


def import_tistools():
    """Return the real tistools package, importing it safely if needed."""
    mod = sys.modules.get("tistools")
    if mod is not None and getattr(mod, "__file__", None):
        return mod
    for name in [m for m in sys.modules if m == "tistools" or m.startswith("tistools.")]:
        del sys.modules[name]
    saved = sys.path[:]
    sys.path = [p for p in sys.path if not _shadows_tistools(p)]
    try:
        import tistools
    except ImportError as e:
        raise ImportError(
            f"Could not import tistools ({e}). inftools.istar needs the tistools "
            "package (APPTIS/tistools) installed, e.g. `pip install -e tistools`."
        ) from e
    finally:
        sys.path = saved
    return tistools


tistools = import_tistools()
