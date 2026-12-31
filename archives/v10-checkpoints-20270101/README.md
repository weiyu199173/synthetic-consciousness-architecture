# V10 state checkpoints
22 actual NumPy compressed checkpoints: 15 primary first-seed states, 4 update-rate first-seed states, 3 full-batch snapshots containing all 36 learned prototype states. ZIP is split into 2 MiB chunks to make independent blob verification practical.
Run `python restore.py` in this directory to reconstruct the original ZIP. SHA-256 verification checks every part and the combined file. The ZIP contains a manifest of the individual checkpoint contents. Do not confuse first-seed and full-batch checkpoints.
