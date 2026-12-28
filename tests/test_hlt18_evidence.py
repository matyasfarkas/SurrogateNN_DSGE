import json
from pathlib import Path
import shutil

import pytest


@pytest.fixture
def evidence(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from check_hlt18_evidence import verify

    for name in ("schur", "schur_gpu", "gradient"):
        shutil.copyfile(root / "docs" / f"hlt18_{name}.json", tmp_path / f"hlt18_{name}.json")
    return verify


def test_hlt18_evidence(evidence, tmp_path):
    evidence(tmp_path)


@pytest.mark.parametrize("field,value", [("passed", True), ("complete", False), ("pilot", True)])
def test_cannot_promote_failed_posterior_or_pilot(evidence, tmp_path, field, value):
    path = tmp_path / "hlt18_schur.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        evidence(tmp_path)
