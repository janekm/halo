# MotionRig

**Track** `ft-meta` · **Model** `meta-models/Muse-Glimmer-30B` · **Best-use track** Modal
Team lead: @janekm
Planned public branch: `janekm/halo:work`

## What changed

We trained a LoRA adapter with Halo on two B200s. Given rest views and a synchronized front and side filmstrip, the model proposes a skeleton, stiffness and keyframes together. A separate solver fits shared pivots, joint rotations and skin weights against the observed motion. It ties weights across mesh seams and exports a skinned GLB.

## Result

Over 48 characters and seeds 42, 43 and 44 on one B200, the mean video composite rose from 47.57842148017183 to 55.65484669522925. The physics component accounted for most of the gain. The adapter produced fewer frozen sequences but more invalid skeletons. The paired comparison after fitting also found lower mean surface error.

## Reproduction

Run in the Halo Blackwell image from the competition checkout. The model score is computed before the solver. [Validation](../projects/motionrig/VALIDATION.md) describes the motion controls and data preparation.

```bash
bash projects/motionrig/eval_pair.sh janekm/motionrig-video-eval-v2 janekm/motionrig-glimmer-30b-sft /tmp/motionrig
```

## Prior work and limits

The model uses Meta Muse Glimmer, Seed3D Articulation-XL and CodePawl releases of 100STYLE, CMU and Parkour motion, and the submission manifest records attribution for the video2rig-mac augmentation workflow and prior methods. Our artist-rig skin comparison uses Pose-Interpolation Smoothness (PIS), while the rig control studies draw on TokenRig, Rocketbox, RigNet, and Quaternius assets, with extra synthetic coordinate colours supplied in the camera experiment. Distinct staged performances use pi-H3 references and offline MuJoCo projection.

The evaluation uses synthetic views and shared procedural action families. Text-only performance declined in the earlier multitask evaluation. A lower edge strain can accompany less movement. [Rig controls](../projects/motionrig/RIG_CONTROLS.md) compare TokenRig and motion fitting. TokenRig places joints more accurately. The Rocketbox experiment requires sparse surface tracks. The [artist-rig study](../projects/motionrig/RIGNET.md) isolates skin refinement with a supplied skeleton.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @janekm, 2026-12-05
