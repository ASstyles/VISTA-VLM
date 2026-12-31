#!/usr/bin/env python3
"""VISTA-VLM V8.2 Artifact Manifest SHA-256 Verifier."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import verify_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 integrity of a V8.2 run artifact directory.")
    parser.add_argument("--artifact-dir", required=True)
    args = parser.parse_args()

    result = verify_artifact_manifest(args.artifact_dir)
    print(json.dumps(result, indent=2))
    return 0 if result.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
