"""Bound a Blender vertex group deletion in a separate, pinned TokenRig checkout.

Use only on a disposable local copy of the upstream parser. Model inference,
vertex assignment, transfer and weight truncation remain the upstream code.
"""

import argparse
import hashlib
from pathlib import Path

PARSER_SHA256 = "ac186556d424b2581d0127e579440e605909f2420ae9e48bf8f401db31114a39"


def fix_export(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != PARSER_SHA256:
        raise ValueError("Expected the unmodified TokenRig parser at 273b691d")
    original = b"ob.vertex_groups[name].remove(range(990))"
    if content.count(original) != 1:
        raise ValueError("Unexpected vertex group cleanup")
    path.write_bytes(content.replace(original, b"ob.vertex_groups[name].remove(range(min(990, len(ob.data.vertices))))"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    fix_export(parser.parse_args().checkout / "src/rig_package/parser/bpy.py")
