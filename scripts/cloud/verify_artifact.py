#!/usr/bin/env python3
"""
VISTA-VLM V8.1 Artifact Manifest Verifier.
Verifies SHA-256 hashes and byte sizes of all artifacts in a training run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from vista_vlm.cloud.runtime import verify_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify artifact_manifest.json SHA-256 digests.")
    parser.add_argument("manifest", help="Path to artifact_manifest.json or directory containing it.")
    args = parser.parse_args()

    m_path = os.path.join(args.manifest, "artifact_manifest.json") if os.path.isdir(args.manifest) else args.manifest
    ok, errs = verify_artifact_manifest(m_path)
    out = {"manifest": m_path, "verified": ok, "errors": errs}
    print(json.dumps(out, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
