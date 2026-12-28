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
