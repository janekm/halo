"""Seed the published TokenRig demo once per file and account for every attempted rig.

Run from the separate VAST-AI-Research/SkinTokens checkout at
273b691d35989d71cd17ff2895fdc735097b92d1 with PYTHONPATH set to that checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from pathlib import Path

import demo
import numpy as np
import torch

logger = logging.getLogger(__name__)


def generate(source: Path, dest: Path, seed: int, supplied: bool, postprocess: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    demo.run_rig(
        filepaths=[source],
        output_paths=[dest],
        model_ckpt=demo.MODEL_CKPTS[0],
        hf_path=None,
        top_k=5,
        top_p=0.95,
        temperature=1.0,
        repetition_penalty=2.0,
        num_beams=10,
        use_skeleton=supplied,
        use_transfer=True,
        use_postprocess=postprocess,
    )
    if not dest.is_file() or dest.read_bytes()[:4] != b"glTF":
        raise ValueError("No GLB produced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--supplied", action="store_true")
    parser.add_argument("--postprocess", action="store_true", help="Apply the upstream voxel skin postprocessor")
    parser.add_argument("--resume", action="store_true", help="Skip all recorded attempts, including failures")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    paths = sorted(args.input.resolve().rglob("*.glb"))
    if not paths or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Expected inputs and distinct seeds")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    journal = args.output / "records.jsonl"
    seen = {}
    if args.resume:
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            key = row["seed"], row["file"]
            if (
                key in seen or row["supplied_skeleton"] != args.supplied
                or row.get("postprocess", False) != args.postprocess
            ):
                raise ValueError("Inconsistent generation journal")
            seen[key] = row
    server = demo.start_bpy_server()
    demo.wait_for_bpy_server()
    demo.load_model(demo.MODEL_CKPTS[0], None)
    completed = sum("output_sha256" in r for r in seen.values())
    with journal.open("a" if args.resume else "x") as log:
        for seed in args.seeds:
            for source in paths:
                relative = source.relative_to(args.input.resolve())
                prior = seen.get((seed, str(relative)))
                if prior is not None:
                    if prior["sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
                        raise ValueError("Changed input file")
                    continue
                if server.poll() is not None:
                    logger.warning("Restarting Blender after exit %s", server.returncode)
                    server = demo.start_bpy_server()
                    demo.wait_for_bpy_server()
                dest = args.output.resolve() / str(seed) / relative
                record = {
                    "file": str(relative),
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "seed": seed,
                    "supplied_skeleton": args.supplied,
                    "postprocess": args.postprocess,
                }
                start = time.monotonic()
                try:
                    generate(source, dest, seed, args.supplied, args.postprocess)
                    record["output_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
                    completed += 1
                except Exception as exc:
                    logger.exception("Generation failed on %s", relative)
                    record["error"] = type(exc).__name__
                    if server.poll() is not None:
                        record["server_exit"] = server.returncode
                record["seconds"] = time.monotonic() - start
                print(json.dumps(record), file=log, flush=True)
    if not completed:
        raise RuntimeError("No successful generations")


if __name__ == "__main__":
    main()
