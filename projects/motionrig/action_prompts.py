"""A paired check of how changing a caption or camera affects a generated motion."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from .action_films import SOURCES, STAMPS, read_variant
from .native_films import PROMPT
from .native_films import STAMPS as ORIGINAL
from .schema import SYSTEM_PROMPT

logger = logging.getLogger(__name__)
CONDITIONS = ("blind", "profile", "matched", "swapped")
CAPTIONS = {
    "Dance": "The character dances", "Run": "The character runs",
    "Idle": "The character idles", "Roll": "The character rolls",
    "Jump": "The character jumps", "Wave": "The character waves",
    "Swimming_Fast": "The character swims quickly", "Out_Of_Water": "The character flops out of water",
}


def instruction(actions, action, condition):
    """Return the exact camera convention and the sole permitted textual intervention."""
    if condition not in CONDITIONS or action not in (0, 1) or len(set(actions)) != 2:
        raise ValueError("Expected two distinct actions and a known prompt variant")
    template = PROMPT.replace(str(ORIGINAL), str(STAMPS))
    if condition in ("matched", "swapped"):
        idx = action if condition == "matched" else 1 - action
        template = template.replace(").\nJointly", f') for action: "{CAPTIONS[actions[idx]]}".\nJointly')
    return ("physical" if condition == "profile" else "train"), template


def generate(folder, output, adapter, batch_size, chat_template):
    import torch  # noqa: PLC0415

    from .eval_motionrig import _generate_batch, _load_model_and_processor  # noqa: PLC0415

    records = json.loads((folder / "index.json").read_text())
    sources = json.loads(SOURCES.read_text())
    if len(records) != 24 or not chat_template.is_file() or batch_size < 1:
        raise ValueError("Missing template, incomplete data or invalid batch size")
    pixels = {}
    for item, src in zip(records, sources, strict=True):
        if item["name"] != src["name"] or item["source"] != src["sha256"]:
            raise ValueError("Source mismatch")
        for view in ("train", "physical"):
            pixels[item["name"], view] = read_variant(folder, item, view)
    net, processor = _load_model_and_processor(
        "meta-models/Muse-Glimmer-30B", adapter, "1297fd7dfeac4598948a5d15886968435c81c2b7", str(chat_template),
    )
    with output.open("x") as stream:
        for condition in CONDITIONS:
            for i in range(0, len(records), batch_size):
                selected = sources[i:i + batch_size]
                # The matched and swapped batches share identical caption strings
                # and order. Only the second image differs within each pair.
                for text_id in (0, 1):
                    action = 1 - text_id if condition == "swapped" else text_id
                    batch = []
                    for source in selected:
                        view, prompt = instruction(source["actions"], action, condition)
                        images = pixels[source["name"], view]
                        batch.append(([images[0], images[1 + action]], SYSTEM_PROMPT, prompt))
                    start = time.monotonic()
                    predictions = _generate_batch(net, processor, batch, seed=42, max_new_tokens=2600, temperature=0.)
                    for src, text in zip(selected, predictions, strict=True):
                        row = {"name": src["name"], "action": action, "condition": condition, "text": text}
                        print(json.dumps(row), file=stream)
                    stream.flush()
                    logger.info(
                        "%s %d %d, %d predictions in %.2fs, peak %.1f GB",
                        condition, i, action, len(batch), time.monotonic() - start, torch.cuda.max_memory_allocated() / 1e9,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--films", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--template", type=Path, default=Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    generate(args.films, args.output, args.adapter, args.batch_size, args.template)
