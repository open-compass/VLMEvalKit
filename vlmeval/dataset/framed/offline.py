"""Load the real adapter/base without package initializers that load .env/judges.

For offline verification only: parent packages are namespaces pointing to the
actual source tree. Dataset/base/SMP implementations are not stubbed or replaced.
"""

import importlib
import socket
import sys
import types
from pathlib import Path


def disable_network():

    def deny(*args, **kwargs):
        raise RuntimeError('Network access is disabled during FRAMED offline verification')

    socket.socket.connect = deny
    socket.socket.connect_ex = deny


def load_adapter():
    root = Path(__file__).resolve().parents[2]
    for name, path in [
        ('vlmeval', root),
        ('vlmeval.dataset', root / 'dataset'),
        ('vlmeval.dataset.utils', root / 'dataset/utils'),
    ]:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
    return importlib.import_module('vlmeval.dataset.framed').FRAMED
