"""Tests for global CUDA enable/disable configuration."""

import rusket
from rusket._internal._config import (
    _auto_detect_cuda,
    _resolve_cuda,
    disable_cuda,
    enable_cuda,
    is_cuda_enabled,
)


def test_default_without_cuda_hardware():
    """CUDA may be auto-enabled on import if hardware is present; test the toggle API."""
    disable_cuda()  # reset
    assert is_cuda_enabled() is False


def test_enable_disable_toggle():
    """enable_cuda / disable_cuda toggles the global flag."""
    disable_cuda()
    assert is_cuda_enabled() is False

    enable_cuda()
    assert is_cuda_enabled() is True

    disable_cuda()
    assert is_cuda_enabled() is False


def test_resolve_cuda_explicit_true():
    """Explicit use_cuda=True always wins, even if global is off."""
    disable_cuda()
    assert _resolve_cuda(True) is True


def test_resolve_cuda_explicit_false():
    """Explicit use_cuda=False always wins, even if global is on."""
    enable_cuda()
    assert _resolve_cuda(False) is False
    disable_cuda()


def test_resolve_cuda_none_follows_global():
    """use_cuda=None falls back to the global setting."""
    disable_cuda()
    assert _resolve_cuda(None) is False

    enable_cuda()
    assert _resolve_cuda(None) is True

    disable_cuda()


def test_model_inherits_global_cuda():
    """Models created after enable_cuda() should have use_cuda=True."""
    disable_cuda()
    model_cpu = rusket.ALS(factors=8)
    assert model_cpu.use_cuda is False

    enable_cuda()
    model_gpu = rusket.ALS(factors=8)
    assert model_gpu.use_cuda is True

    disable_cuda()


def test_model_override_when_global_enabled():
    """Per-model use_cuda=False overrides the global enable_cuda()."""
    enable_cuda()
    model = rusket.ALS(factors=8, use_cuda=False)
    assert model.use_cuda is False
    disable_cuda()


def test_public_api_exports():
    """enable_cuda / disable_cuda / is_cuda_enabled are importable from rusket."""
    assert hasattr(rusket, "enable_cuda")
    assert hasattr(rusket, "disable_cuda")
    assert hasattr(rusket, "is_cuda_enabled")


# ── Backward compatibility ──────────────────────────────────────────────────


def test_backward_compat_enable_gpu():
    """Old enable_gpu / disable_gpu / is_gpu_enabled still work."""
    assert hasattr(rusket, "enable_gpu")
    assert hasattr(rusket, "disable_gpu")
    assert hasattr(rusket, "is_gpu_enabled")

    rusket.disable_gpu()
    assert rusket.is_gpu_enabled() is False

    rusket.enable_gpu()
    assert rusket.is_gpu_enabled() is True

    rusket.disable_gpu()


def test_backward_compat_use_gpu_kwarg():
    """Old use_gpu kwarg still accepted by models."""
    disable_cuda()
    model = rusket.ALS(factors=8, use_gpu=True)
    assert model.use_cuda is True
    disable_cuda()


def test_auto_detect_callable():
    """_auto_detect_cuda runs without error."""
    _auto_detect_cuda()
    disable_cuda()  # reset


# ── Regression: deferred autodetect must not override an explicit call ──────


def _stub_cupy_with_device(monkeypatch, device_count: int = 1):
    """Install a fake ``cupy`` module reporting `device_count` CUDA devices."""
    import importlib.machinery
    import sys
    import types
    from typing import Any

    cupy: Any = types.ModuleType("cupy")
    cupy.__spec__ = importlib.machinery.ModuleSpec("cupy", loader=None)
    cupy.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: device_count))
    monkeypatch.setitem(sys.modules, "cupy", cupy)


def test_is_cuda_enabled_runs_pending_probe(monkeypatch):
    """is_cuda_enabled() must resolve a pending autodetect, not just read the stale flag."""
    import rusket._internal._config as _config

    _stub_cupy_with_device(monkeypatch, device_count=1)
    monkeypatch.setattr(_config, "_CUDA_ENABLED", False)
    monkeypatch.setattr(_config, "_CUDA_AUTODETECT_PENDING", True)

    assert is_cuda_enabled() is True
    disable_cuda()  # reset


def test_explicit_disable_wins_over_pending_autodetect(monkeypatch):
    """disable_cuda() must cancel a pending probe so it can't silently re-enable CUDA later."""
    import rusket._internal._config as _config

    _stub_cupy_with_device(monkeypatch, device_count=1)
    monkeypatch.setattr(_config, "_CUDA_ENABLED", False)
    monkeypatch.setattr(_config, "_CUDA_AUTODETECT_PENDING", True)

    disable_cuda()

    assert _config._CUDA_AUTODETECT_PENDING is False
    assert is_cuda_enabled() is False
    assert rusket.ALS(factors=8).use_cuda is False
    disable_cuda()  # reset


def test_explicit_enable_wins_over_pending_autodetect(monkeypatch):
    """enable_cuda() must also cancel a pending probe, so it isn't re-run and doesn't disable CUDA."""
    import rusket._internal._config as _config

    _stub_cupy_with_device(monkeypatch, device_count=0)  # probe would find no device
    monkeypatch.setattr(_config, "_CUDA_ENABLED", False)
    monkeypatch.setattr(_config, "_CUDA_AUTODETECT_PENDING", True)

    enable_cuda()

    assert _config._CUDA_AUTODETECT_PENDING is False
    assert is_cuda_enabled() is True
    disable_cuda()  # reset
