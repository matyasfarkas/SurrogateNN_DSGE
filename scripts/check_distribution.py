"""Reject accidental inclusion of local experiments or restricted model files."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


def check_file(path, data):
    name = PurePosixPath(path).name
    if (name in {"Smets_Wouters_2007_HLT.jl", "Smets_Wouters_2007_linear.jl",
                 "usmodel_data.mat", "hlt_gpu_replay.tar.gz", "draws.npz"}
            or (path.startswith("benchmarks/results/") and path != "benchmarks/results/test_payloads.json")
            or re.search(rb"/Volumes/[^/\s]+/[^/\s]+/Documents/GitHub/", data)):
        raise ValueError(f"Private, restricted or machine-specific file: {path}")


def check(folder: Path):
    wheels = list(folder.glob("*.whl"))
    sources = list(folder.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("Expected one wheel and one source distribution in a clean directory")
    with zipfile.ZipFile(wheels[0]) as wheel:
        for name in wheel.namelist():
            check_file(name, wheel.read(name))
        if "surrogatenn_dsge/__init__.py" not in wheel.namelist():
            raise ValueError("Missing package in wheel")
    required = {"LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "paper/model_source_provenance.json",
                "docs/hlt41_design.json", "docs/hlt_normalized_cpu.csv", "docs/hlt41_gpu_comparison.json",
                "docs/hlt41_sweep.json", "docs/hlt41_sweep.md", "scripts/check_paper_evidence.py",
                "benchmarks/results/test_payloads.json", "src/surrogatenn_dsge/__init__.py"}
    with tarfile.open(sources[0]) as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = member.name.split("/", 1)[1]
            check_file(path, archive.extractfile(member).read())
            required.discard(path)
    if required:
        raise ValueError(f"Missing source files: {sorted(required)}")
    print("Distribution contents passed:", wheels[0].name, sources[0].name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
