"""Write a sealed, validated submission.json for the Track 1 Development phase.

Usage (Python >= 3.13 with qfbench2-common v2.5.1 installed):
  python make_descriptor.py --digest sha256:<64 hex> --repository <dockerhub-user>/t1-smol [--registry docker.io]
                            [--out submission.json]

The descriptor follows the published fixture contracts/fixtures/c5/coding_dev.json, with the House model row from
docs/HOUSE-MODEL.md. It is validated here with a placeholder team_id, then written WITHOUT team_id and
descriptor_digest: `qfbench2 submission pack` sets the team_id derived from your team number and Team Key and seals
the digest (it refuses a team_id that disagrees with the derived one, so none is written).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

from qfbench2_common.contracts.descriptor import SubmissionDescriptor, seal_descriptor_digest

HOUSE_MODEL = {  # docs/HOUSE-MODEL.md, "Descriptor disclosure"
    "name": "nvidia/nemotron-3-super-120b-a12b",
    "version": "rl-030326-fp8",
    "revision": "rl-030326-fp8",
    "training_cutoff": "unpublished",
    "access": "api",
}


def build(digest: str, registry: str, repository: str, phase: str = "dev") -> dict:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise SystemExit(f"--digest must look like sha256:<64 hex>, got {digest!r}")
    body = {
        "schema_version": "1.1.0",
        "interface_version": "2.0",
        "competition_id": f"agenthon2026-coding-{phase}",  # Final: agenthon2026-coding-final
        "team_id": "team-placeholder-replaced-by-pack",
        "track": "coding",
        "phase": phase,
        "category": "api",
        "image": {"registry": registry, "repository": repository, "digest": digest},
        "image_access": "public",
        "models": [HOUSE_MODEL],
        "license": "MIT",
    }
    SubmissionDescriptor.from_mapping(seal_descriptor_digest(body))  # the toolkit's own parser: raises if invalid
    del body["team_id"]  # pack fills in the derived id and seals
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--digest", required=True, help="the pushed image's digest, sha256:<64 hex>")
    parser.add_argument("--registry", default="docker.io")
    parser.add_argument("--repository", required=True, help="for Docker Hub: <your user>/t1-smol")
    parser.add_argument("--out", default="submission.json")
    parser.add_argument("--phase", choices=("dev", "final"), default="dev",
                        help="final for the one Final upload (competition_id agenthon2026-coding-final, phase final)")
    args = parser.parse_args()
    body = build(args.digest, args.registry, args.repository, args.phase)
    pathlib.Path(args.out).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: validated; now run `qfbench2 submission pack --descriptor {args.out} "
          "--team-number <N> --out submission.zip`")


if __name__ == "__main__":
    main()
