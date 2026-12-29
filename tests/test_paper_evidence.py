import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_paper_evidence

    return check_paper_evidence


@pytest.fixture
def comparison():
    return json.loads((ROOT / "docs/hlt41_gpu_comparison.json").read_text())


def test_public_summary(checker):
    checker.main()


def test_cannot_drop_a_rejection(checker, comparison):
    plan = json.loads((ROOT / "docs/hlt41_design.json").read_text())
    with (ROOT / "docs/hlt_normalized_cpu.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.remove(next(row for row in rows if row["reference"] == "root_count_rejection"))
    with pytest.raises(ValueError, match="Missing"):
        checker.check_design(rows, plan, comparison)


def test_cannot_promote_failed_stream(checker, comparison):
    run = comparison["streams"]["on"]
    run["passed"] = True
    run["ess_rate_speedup"] = {}
    with pytest.raises(ValueError, match="Ineligible"):
        checker.check_hmc(run, comparison["config"])


def test_cannot_inflate_speed_ratio(checker, comparison):
    run = comparison["streams"]["off"]
    run["ess_rate_speedup"]["min_bulk_ess_per_second"] *= 2
    with pytest.raises(ValueError, match="Wrong speed ratio"):
        checker.check_hmc(run, comparison["config"])


@pytest.mark.parametrize("change, message", [
    (lambda pairs: pairs.pop("64"), "Missing"),
    (lambda pairs: pairs["32"]["gpu"]["config"].update(initial_sha256="0"*64), "starts"),
    (lambda pairs: pairs["64"]["cpu"].update(keys_sha256="1"*64), "random stream"),
    (lambda pairs: pairs["16"]["gpu"]["diagnostics"]["parameters"].popitem(), "labels"),
    (lambda pairs: pairs["32"]["cpu"]["diagnostics"].update(min_tail_ess=800), "min_tail_ess"),
    (lambda pairs: pairs["16"]["gpu"]["diagnostics"].update(divergences=1), "convergence"),
    (lambda pairs: pairs["32"]["ess_rate_speedup"].update(min_bulk_ess_per_second=99), "ratio"),
    (lambda pairs: pairs["128"]["cpu"].update(restored_chunks=0), "checkpoint"),
    (lambda pairs: pairs["128"]["ess_rate_speedup"].update(min_bulk_ess_per_total_second=12),
     "speedup metrics"),
])
def test_cannot_misreport_sweep(checker, comparison, change, message):
    sweep = json.loads((ROOT / "docs/hlt41_sweep.json").read_text())
    change(sweep["comparisons"])
    with pytest.raises(ValueError, match=message):
        checker.check_sweep(sweep, comparison["config"])


@pytest.mark.parametrize("field, message", [("std", "SD ratio"), ("tail_ess_per_second", "ESS/s")])
def test_sweep_checks_parameter_metrics(checker, comparison, field, message):
    sweep = json.loads((ROOT / "docs/hlt41_sweep.json").read_text())
    params = sweep["comparisons"]["64"]["gpu"]["diagnostics"]["parameters"]
    params[comparison["config"]["names"][0]][field] *= 2
    with pytest.raises(ValueError, match=message):
        checker.check_sweep(sweep, comparison["config"])
