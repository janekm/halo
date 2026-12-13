# Can motion recover the rig?

[Artist skinning](RIGNET.md) holds the joints fixed. Here we discard the skeleton, weights, transforms, names, materials and animation. [TokenRig](https://github.com/VAST-AI-Research/SkinTokens/tree/273b691d35989d71cd17ff2895fdc735097b92d1) receives only the triangle mesh. MotionRig starts from that prediction and gets an additional calibration signal. This is a comparison of rigging **with and without motion observations**. It does not establish a new mesh-only ranking or measure the Halo adapter.

## What is hidden

We retained the official 270-model RigNet test list and used eight other identities for development. The input and output [hashes](artifacts/rignet/topology/geometry.jsonl) cover every identity. The specialist ran once per mesh, seed 42, beam width 10, including upstream voxel postprocessing. The [extraction plan](artifacts/rignet/topology/export.json) and [fitting plan](artifacts/rignet/topology/protocol.json) record the settings.

An independent process moved each artist rig using 24 random poses. It supplied coordinates of at most 192 corresponding surface points quantized to 1/1024 of the longest side. These are **synthetic 3D tracks**, with known correspondence even when occluded. The solver never reads the reference rig, the sampled angles or the unobserved surface.

After serializing the new joints, parents and weights, we generated independent slow and fast sweeps of 12 poses each. Each method fitted rotations and root displacement to up to 64 **different** points. The surface error weights each remaining vertex by incident rest area and excludes coincident copies of either set of points. It retains translation. The velocity measure compares frame differences within each sweep. Geometry uses symmetric distances between joint sets and between five evenly spaced samples per bone. It does not check semantic labels.

## Where the gains come from

1. **Fit pose, pivots and skin.** The [pose fit](capture_fit.py) uses the cumulative skin weight of each subtree. Moving a pivot changes the surface in proportion to that weight and the difference between its parent's rotation and its own. The [pivot solver](pivot_fit.py) removes the part of each correction that could equally well come from per-frame root motion and joint rotation. A [graph solve](capture_graph.py) propagates residuals and preferred edge directions to unobserved vertices. Each vertex then gets a nonnegative, unit-sum fit to at most four joint trajectories.
2. **Remove unsupported articulation.** Collapse a low-motion link into its parent only when both sides have at least two markers' worth of support. Transfer the influence mass and repeat the fit. Low motion alone cannot distinguish a redundant joint from a useful joint the action never excites.
3. **Find missing branches.** Cluster markers whose pairwise distances stay nearly fixed. In a prospective parent's coordinate frame, a rigid child should rotate about a fixed point. The [branch search](motion_branches.py) fits these centers, moves a misplaced pivot or adds a joint, propagates the assignment along the mesh and calibrates one last time. The matched control gets the same last solve without adjusting the branch structure.

## Results

All 270 outputs were generated. On mesh 8210, one vertex referenced only by 12 zero-area faces was missing at import. We recorded the failure. The following means cover 269 paired rigs. Distances are percentages of the longest rest dimension, lower is better.

| Rig | Joints | Joint distance | Bone distance | Surface | Slow | Fast | Velocity |
|---|---:|---:|---:|---:|---:|---:|---:|
| TokenRig | 26.70 | 4.415 | 3.109 | 0.604 | 0.373 | 0.834 | 0.534 |
| Alternating graph fit | 26.70 | 4.235 | 2.925 | 0.511 | 0.314 | 0.707 | 0.454 |
| Account for pose uncertainty | 26.70 | 4.087 | 2.820 | 0.448 | 0.274 | 0.623 | 0.401 |
| Remove redundant links | 22.26 | 3.447 | 2.352 | 0.438 | 0.267 | 0.610 | 0.390 |
| Same final fit without discovery | 22.26 | 3.365 | 2.287 | 0.418 | 0.254 | 0.581 | 0.373 |
| Branch discovery, before final fit | 23.03 | 3.069 | 2.171 | 0.420 | 0.257 | 0.583 | 0.374 |
| Full fit | 23.03 | 3.011 | 2.116 | 0.390 | 0.239 | 0.541 | 0.348 |

The paired mean changes in percentage points were −0.214 [−0.244, −0.186] for surface error and −1.404 [−1.570, −1.254] for joint distance. The bone distance change was −0.992 [−1.096, −0.893]. The final fit retained 99.90% of the target's average step length. Intervals resample whole models 10,000 times, seed 20261213. Both primary upper endpoints are below zero and both secondary checks pass.

Surface error and joint distance each improved on 251/269 pairs. All three distances improved together on 234. Against the matched control, branch discovery lowered joint error on 116 cases and raised it on one. It lowered surface error on 75 and raised it on 42. The output still averages more joints than the artist rigs. Including the failed import with the same rigid fallback for all methods gives 0.616% to 0.403% surface error and 4.446% to 3.047% joint distance. See [every score](artifacts/rignet/topology/test/scores/scores.jsonl) and [all paired intervals](artifacts/rignet/topology/summary.json).

## Reproduce

Use the pinned [RigNet source files](RIGNET.md#reproduce) under `$p/source` and the [TokenRig environment and parser fix](RIG_CONTROLS.md). Set `entry` to this checkout and `TOKENRIG` to that external checkout. Generate only from the bare directories. The preparation and analysis steps use NumPy, PyTorch, SciPy, Pillow and pygltflib.

```bash
python -m projects.motionrig.rignet_mesh --source "$p/source" --output "$p/bare"
for group in dev test; do
  (
    cd "$TOKENRIG"
    export PYTHONPATH="$TOKENRIG"
    .venv/bin/python "$entry/projects/motionrig/run_tokenrig.py" --input "$p/bare/$group" \
      --output "$p/pred-$group" --seeds 42 --postprocess
  )
  for stage in prepare freeze evaluate; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m projects.motionrig.rignet_topology "$stage" \
      --source "$p/source" --output "$p/topology/$group" --rigs "$p/pred-$group" \
      --index "$p/bare/geometry.jsonl" --group "$group" --workers 12
  done
done
python -m projects.motionrig.topology_report "$p/topology/test" "$p/topology/summary.json"
```

The final command also accepts the checked-in test directory and a new output filename. The measured version preceded the addition of optional per-axis confidence and camera inputs to the shared routines. The default 3D path and recorded rows are unchanged.

## Graph Correction of TokenRig Skeletons on RigNet and Quaternius

[Separate from the Halo LoRA score](RIG_PRIOR.md)

## Two views on hidden surfaces

In a second standalone study separate from the Halo model result, we evaluated 269 of 270 RigNet meshes after excluding one invalid mesh. Two synthetic cameras provided extra rest XYZ colour information alongside the renders. Compared with 0.944% error for raw TokenRig, calibration reduced error to 0.807% using the front view and to 0.720% using two calibrated views.

[Camera protocol](artifacts/rignet/stereo/protocol.json) · [Scores](artifacts/rignet/stereo/test/summary.json) · [Images and visibility](view_tracks.py) · [Pivot and skin fitting](visible_fit.py)

## Error across interpolated frames

Separate from the Halo model result, this standalone benchmark tests opposite actions across 24 Quaternius assets with two directions per asset, including 12 fish from one pack, rendered from six synthetic coordinate-coloured views at each of two cameras. Calibrating on the other action with small translations and evaluating raw TokenRig against the calibrated rig under the same pose solver lowered observed error from 0.960% to 0.751% of the longest rest side, while held-out error moved only from 9.739% to 9.650%. Solved motion reached only 57.4% of reference travel, failing the 90-110% travel criterion.

As a repeated diagnostic on the same 24 Quaternius characters, we tested paired directions of two native motions per character with synthetic rest XYZ colours, withholding the same 15 odd times while comparing 6 versus 16 evenly spaced input times in each of two views. Moving from 6 to 16 input times drops mean held-out error for the motion-calibrated rig with bounded bone translations from 8.536% to 2.586% of the longest rest side, while motion travel rises from 57.4% to 97.54%. At 16 input times, the raw rig paired with the identical pose fitter and fixed bone lengths averages 2.745%, and the calibrated rig with bounded bone translations wins on 21 of 24 actors. Direct cubic interpolation reaches 2.157% held-out error on these same assets, though it increases edge error.

[Six-key protocol](artifacts/new_actions/transfer/protocol.json) · [Scores](artifacts/new_actions/transfer/summary.json) · [Sampling protocol](artifacts/new_actions/sampling/protocol.json) · [Matched times](artifacts/new_actions/sampling/summary.json)
