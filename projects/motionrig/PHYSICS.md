# Offline MuJoCo pass

In a third standalone study separate from the Halo model result, we ran offline MuJoCo centre-of-mass and angular-momentum projection across 24 staged clips. The step approximates homogeneous mass by voxelizing each mesh and applies artist contact times together with slip and ground constraints, avoiding floaty jumps without performing torque simulation or proving full dynamics or learning. Measured from exported GLBs at 120 Hz, material slide speed near the floor averaged across the clips dropped from 60.41 to 14.10 mm/s.

[Inference](physics.py) · [Mass and angular momentum](centroidal.py) · [Floor contact](contact_fit.py) · [Playback measurements](artifacts/showcase/playback.json) · [Export and replay tests](tests/test_centroidal.py)
