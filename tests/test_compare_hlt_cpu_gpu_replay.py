import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from compare_hlt_cpu_gpu_replay import compare

    bundle = tmp_path / "hlt_gpu_replay"
    bundle.mkdir()
    (tmp_path / "results").mkdir()
    names = [f"p{i}" for i in range(41)]
    draws = [{"id": str(i)} for i in range(35)]
    design = json.dumps(dict(names=names, draws=draws))
    reference = "\n".join(json.dumps(dict(
        draw=d, names=names, stable=26, expected=26, status="ok", factor_gradient=[0.] * 41,
    )) for d in draws)
    (bundle / "verified.json").write_text(design)
    (bundle / "verified.jsonl").write_text(reference)
    metrics = {k: {"tolerance_ratio": 0.1} for k in (
        "steady", "log_productivity", "units", "policy", "periods", "likelihood", "gradient",
    )}
    for name, batch in (("staged-1", 1), ("staged-8", 8), ("staged-32", 32), ("numpyro", 8)):
        for device, path, cost in (("cpu", tmp_path / f"cpu-{name}.json", 2.),
                                   ("gpu", tmp_path / "results" / f"{name}.json", 1.)):
            rows = []
            for i in range(0, len(draws), batch):
                points = draws[i:i + batch]
                seconds = (cost * batch if i else 100.) / len(points)
                rows.extend(dict(d, seconds=seconds, passed=True, reference="ok", **metrics) for d in points)
            path.write_text(json.dumps(dict(
                device=device, device_kind=device, algorithm="schur_gpu", jax="test",
                batch_size=batch, numpyro=name == "numpyro", normalized=True, balanced=True,
                analytical=True, square_root=True, tolerances={}, results=rows,
                design_sha256=hashlib.sha256(design.encode()).hexdigest(),
                reference_sha256=hashlib.sha256(reference.encode()).hexdigest(),
                first_batch_seconds=100.,
                warm_seconds_per_point=sum(r["seconds"] for r in rows[batch:]) / (len(rows) - batch),
            )))
    return lambda: compare(tmp_path)


def test_compilation_and_padding_are_not_extra_warm_draws(replay):
    result = replay()
    assert result["outcomes"] == {"ok": 35}
    pair = result["comparisons"]["staged-32"]
    assert pair["warm_speedup"] == pytest.approx(2.)
    assert pair["gpu"]["warm_ms_per_point"] == pytest.approx(32000 / 3)
    assert pair["gpu"]["timed_seconds"] == pytest.approx(132.)


@pytest.mark.parametrize("fault", ["failed", "reference_sha256", "design_sha256", "tolerances", "order"])
def test_refuse_unmatched_speed_claims(tmp_path, replay, fault):
    path = tmp_path / "results/numpyro.json"
    report = json.loads(path.read_text())
    if fault == "failed":
        report["results"][0]["passed"] = False
    elif fault == "order":
        report["results"].reverse()
    else:
        report[fault] = "different"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        replay()
