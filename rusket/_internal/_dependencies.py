from __future__ import annotations

import importlib
import importlib.util
import types
import warnings


def import_optional_dependency(
    name: str,
    extra: str = "",
    errors: str = "raise",
) -> types.ModuleType:
    """Import an optional dependency.

    By default, if a dependency is missing an ImportError with a nice
    message will be raised.

    Parameters
    ----------
    name : str
        The module name.
    extra : str
        Additional text to include in the ImportError message.
    errors : str {'raise', 'warn', 'ignore'}
        What to do when a dependency is not found:
        - raise : Raise an ImportError.
        - warn : Warn that the dependency is missing.
        - ignore : Return None.

    Returns
    -------
    module
    """
    root_pkg = name.split(".", 1)[0]
    try:
        spec = importlib.util.find_spec(root_pkg)
        if spec is not None and root_pkg != name:
            spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        spec = None

    if spec is None:
        msg = f"Missing optional dependency '{root_pkg}'. Use pip or conda to install {root_pkg}."
        if extra:
            msg = f"{msg} {extra}"
        if errors == "raise":
            raise ImportError(msg)
        if errors == "warn":
            warnings.warn(msg, UserWarning, stacklevel=2)
            return None  # type: ignore
        if errors == "ignore":
            return None  # type: ignore
        raise ValueError(f"Invalid value for errors: {errors}")

    return importlib.import_module(name)
