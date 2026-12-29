"""Check whether an optional dependency is available without importing it."""

import importlib.util
import sys


def _dependency_available(name: str) -> bool:
    """Respect loaded, mocked and explicitly blocked modules before probing."""
    module = sys.modules.get(name, False)
    if module is not None and module is not False:
        return True
    if module is None:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
