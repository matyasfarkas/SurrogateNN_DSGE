#!/usr/bin/env python3
"""Fetch the frozen SW07 replication data and verify its exact bytes.

The authoritative project citation is the AEA/OpenICPSR deposit at
https://doi.org/10.3886/E116269V1.  The automated fetch uses an immutable
revision of Johannes Pfeifer's public DSGE_mod mirror because the OpenICPSR web
download requires an interactive session.  The expected file is byte-identical
to the archived benchmark input.  This script never overwrites an existing
file whose checksum is wrong.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import BinaryIO, Callable
from urllib.request import Request, urlopen


DATASET_DOI = "10.3886/E116269V1"
MIRROR_COMMIT = "26c21f79e4c6a6b19b18e6330edc5b23489907a4"
MIRROR_URL = (
    "https://raw.githubusercontent.com/JohannesPfeifer/DSGE_mod/"
    f"{MIRROR_COMMIT}/Smets_Wouters_2007/usmodel_data.mat"
)
EXPECTED_SHA256 = "35e09d915973e89442e50584f790f4859393219818c03ec8f2eead2b8a3c2050"
EXPECTED_BYTES = 13_424


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _validate(payload: bytes) -> None:
    observed = _sha256(payload)
    if len(payload) != EXPECTED_BYTES or observed != EXPECTED_SHA256:
        raise ValueError(
            "SW07 data verification failed: "
            f"expected {EXPECTED_BYTES} bytes and SHA-256 {EXPECTED_SHA256}, "
            f"observed {len(payload)} bytes and {observed}."
        )


def fetch_data(
    output: Path,
    *,
    opener: Callable[..., BinaryIO] = urlopen,
) -> dict[str, object]:
    """Fetch, verify, and atomically write the data to ``output``."""

    output = output.expanduser().resolve()
    if output.exists():
        payload = output.read_bytes()
        _validate(payload)
        return {
            "status": "existing_verified",
            "output": str(output),
            "bytes": len(payload),
            "sha256": _sha256(payload),
            "dataset_doi": DATASET_DOI,
            "mirror_commit": MIRROR_COMMIT,
        }

    request = Request(MIRROR_URL, headers={"User-Agent": "SurrogateNN-DSGE-replication/1"})
    with opener(request, timeout=60) as response:
        payload = response.read()
    _validate(payload)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.part")
    temporary.write_bytes(payload)
    temporary.replace(output)
    return {
        "status": "downloaded_verified",
        "output": str(output),
        "bytes": len(payload),
        "sha256": _sha256(payload),
        "dataset_doi": DATASET_DOI,
        "mirror_commit": MIRROR_COMMIT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination for usmodel_data.mat; an invalid existing file is never overwritten.",
    )
    args = parser.parse_args()
    print(json.dumps(fetch_data(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
