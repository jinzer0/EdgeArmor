"""Resolve legacy ArcFace pickle module names after moving the source package.

This is compatibility code, not a restricted unpickler. Only load trusted weights.
"""

import io
import pickle


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"models.arcface_models", "models.config"}:
            module = "defense.faceshield." + module
        return super().find_class(module, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def loads(data, **kwargs):
    return load(io.BytesIO(data), **kwargs)


Pickler = pickle.Pickler
dump = pickle.dump
dumps = pickle.dumps
