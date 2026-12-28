from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest


def _load_module() -> ModuleType:
    path = Path(__file__).parents[1] / "benchmarks" / "fetch_sw07_replication_data.py"
    spec = importlib.util.spec_from_file_location("fetch_sw07_replication_data", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fetch_verifies_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_module()
    payload = b"frozen-data"
    monkeypatch.setattr(module, "EXPECTED_BYTES", len(payload))
    monkeypatch.setattr(module, "EXPECTED_SHA256", module._sha256(payload))

    def opener(request: object, timeout: int) -> io.BytesIO:
        assert module.MIRROR_URL in request.full_url
        assert timeout == 60
        return io.BytesIO(payload)

    output = tmp_path / "nested" / "usmodel_data.mat"
    report = module.fetch_data(output, opener=opener)

    assert report["status"] == "downloaded_verified"
    assert output.read_bytes() == payload
    assert not (output.parent / f".{output.name}.part").exists()


def test_fetch_rejects_bad_download_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "EXPECTED_BYTES", 4)
    monkeypatch.setattr(module, "EXPECTED_SHA256", "0" * 64)
    output = tmp_path / "usmodel_data.mat"

    with pytest.raises(ValueError, match="verification failed"):
        module.fetch_data(output, opener=lambda *_args, **_kwargs: io.BytesIO(b"bad!"))

    assert not output.exists()


def test_fetch_accepts_verified_existing_file_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    payload = b"already-present"
    monkeypatch.setattr(module, "EXPECTED_BYTES", len(payload))
    monkeypatch.setattr(module, "EXPECTED_SHA256", module._sha256(payload))
    output = tmp_path / "usmodel_data.mat"
    output.write_bytes(payload)

    def no_network(*_args: object, **_kwargs: object) -> io.BytesIO:
        raise AssertionError("network should not be used")

    report = module.fetch_data(output, opener=no_network)
    assert report["status"] == "existing_verified"


def test_fetch_refuses_invalid_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "EXPECTED_BYTES", 4)
    monkeypatch.setattr(module, "EXPECTED_SHA256", "0" * 64)
    output = tmp_path / "usmodel_data.mat"
    output.write_bytes(b"bad!")

    with pytest.raises(ValueError, match="verification failed"):
        module.fetch_data(output, opener=lambda *_args, **_kwargs: io.BytesIO(b"good"))

    assert output.read_bytes() == b"bad!"
