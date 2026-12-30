"""hipho_verifier has to import and run its timeouts without SIGALRM (e.g. on Windows)."""

import importlib
import signal

from vlmeval.dataset.utils import hipho_verifier


def test_module_imports_when_os_is_not_posix(monkeypatch):
    # timeout() returned None outside POSIX, so `@timeout(...)` broke `import vlmeval`.
    monkeypatch.setattr(hipho_verifier.os, "name", "nt")
    try:
        module = importlib.reload(hipho_verifier)
        assert module.are_equal_under_sympy("2", "2.0")
    finally:
        monkeypatch.undo()
        importlib.reload(hipho_verifier)


def test_timeout_context_manager_without_sigalrm(monkeypatch):
    if hasattr(signal, "SIGALRM"):
        monkeypatch.delattr(signal, "SIGALRM")

    with hipho_verifier.timeout(seconds=1):
        result = 1 + 1

    assert result == 2
