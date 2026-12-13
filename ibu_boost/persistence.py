"""
Saving and loading fitted models.

    model.save("model.ibu")                    # ScreeningBooster / Regressor / Classifier
    model = ibu_boost.load("model.ibu")

The file is a pickle with a small header (format tag, library version,
class name). Loading checks the tag and warns when the file was written by
a different ibu_boost version. Like any pickle, **only load files you
trust**: unpickling can run arbitrary code.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

_TAG = "ibu_boost-model"
_FORMAT = 1


def save(obj, path) -> None:
    from . import __version__
    head = dict(tag=_TAG, format=_FORMAT, version=__version__, cls=type(obj).__name__)
    with open(Path(path), "wb") as f:
        pickle.dump(head, f, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    """Load a model written by save(). Only load files you trust."""
    from . import __version__
    with open(Path(path), "rb") as f:
        try:
            head = pickle.load(f)
        except Exception as e:
            raise ValueError(f"{path}: not an ibu_boost model file") from e
        if not isinstance(head, dict) or head.get("tag") != _TAG:
            raise ValueError(f"{path}: not an ibu_boost model file")
        if head.get("format", 0) > _FORMAT:
            raise ValueError(f"{path}: written by a newer ibu_boost ({head.get('version')}); upgrade to load it")
        if head.get("version") != __version__:
            warnings.warn(f"{path} was saved with ibu_boost {head.get('version')}, "
                          f"loading with {__version__}", UserWarning, stacklevel=2)
        return pickle.load(f)
