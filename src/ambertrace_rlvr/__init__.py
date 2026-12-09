"""Deprecated compatibility shim: ``ambertrace_rlvr`` was renamed to ``ambertrace_alignment``.

Importing ``ambertrace_rlvr`` — or any submodule, e.g. ``ambertrace_rlvr.math_env.ambertrace_backend``
— transparently redirects to the matching ``ambertrace_alignment`` module (reusing the *same* module
object, so there is no double-import) and emits a single ``DeprecationWarning``. This package exists
only to keep pre-rename imports and installs working; it will be removed in a future release. Update
imports to ``ambertrace_alignment``.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_OLD = __name__  # "ambertrace_rlvr"
_NEW = "ambertrace_alignment"


class _RenameRedirect(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Redirect any ``ambertrace_rlvr(.*)`` import to the matching ``ambertrace_alignment(.*)`` module,
    reusing the already-initialised target object (avoids loading the subtree twice under two names)."""

    def find_spec(self, name, path=None, target=None):
        if name == _OLD or name.startswith(_OLD + "."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module(_NEW + spec.name[len(_OLD):])

    def exec_module(self, module):  # already fully initialised by import_module in create_module
        pass


if not any(isinstance(f, _RenameRedirect) for f in sys.meta_path):
    sys.meta_path.insert(0, _RenameRedirect())

warnings.warn(
    f"The import package {_OLD!r} has been renamed to {_NEW!r}; {_OLD!r} is a compatibility shim "
    f"that will be removed in a future release. Update your imports to {_NEW!r}.",
    DeprecationWarning,
    stacklevel=2,
)

# Re-point the top-level name so `import ambertrace_rlvr` and `from ambertrace_rlvr import X` resolve to
# the real package (the same module object as `ambertrace_alignment`).
sys.modules[_OLD] = importlib.import_module(_NEW)
