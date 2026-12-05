# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a (post-training track)
- Best-use tracks: `modal`, `nebius`, `lovable`
- Team lead: @janekm
- Branch of the public fork that holds the final code: `work`

## What changed and why

Post-trained `meta-models/Muse-Glimmer-30B` using Halo VLM SFT and physics/silhouette-verified SMPO to jointly solve 3D character rigging and animation from calibrated dual-view video references or text prompts (work in progress).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @janekm, 2026-12-05
