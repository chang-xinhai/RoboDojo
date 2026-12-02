"""Recompute each pair's maximum SDK penetration and verify the measured collision envelopes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

root = Path(__file__).resolve().parent
receipt = json.loads((root / "measurements.json").read_text())
archive = root / "contact-samples.npz"
with archive.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["sample_archive_sha256"]

with np.load(archive, allow_pickle=False) as data:
    source = data["source_vertices_m"]
    source_depth = data["controls"][:, 1]
    points = data["cell_world_vertices_m"]
    cell_index = data["cell_index"]
    cell_start = data["cell_vertex_offsets"]
    offsets = data["reported_point_offsets"]
    separation = data["reported_separation_mm"]
    for group, name in enumerate(data["variants"]):
        rows = np.flatnonzero(data["variant_index"] == group)
        matched = 0
        for row in rows:
            distances = separation[offsets[row]:offsets[row + 1]]
            sdk_depth = -np.min(distances, initial=0.)
            matched += int((sdk_depth > 10.) == (source_depth[row] > 10.))
            for body in range(2):
                indices = np.flatnonzero((cell_index[:, 0] == row) & (cell_index[:, 1] == body))
                cells = [points[cell_start[i]:cell_start[i + 1]] for i in indices]
                candidate = np.vstack(cells)
                original = source[row, body]
                hull = ConvexHull(original)
                planes = hull.equations
                assert np.max(candidate @ planes[:, :3].T + planes[:, 3]) < 2.2e-7
                assert cdist(original, candidate).min(axis=1).max() < 2.2e-7
                volume = sum(ConvexHull(cell).volume for cell in cells)
                assert abs(volume / hull.volume - 1.) < 3.e-6
        expected = receipt["figures"][str(name)]
        assert matched == expected["agreement"] and len(rows) == expected["count"]
        print(f"{name}: {matched}/{len(rows)} decisions agree")

with (root / "strut-window.csv").open(newline="") as stream:
    samples = list(csv.DictReader(stream))
for mode, separated_steps in (("sham", 16), ("edge", 0)):
    rows = [row for row in samples if row["run"] == mode]
    assert [int(row["tick"]) for row in rows] == list(range(94001, 94085))
    count = sum(
        float(row["native_pre_gap_mm"]) > 0.0002 and float(row["sdk_normal_impulse_Ns"]) > 1e-6
        for row in rows
    )
    assert count == separated_steps
    depth = max(-float(row["native_pre_gap_mm"]) for row in rows)
    print(f"{mode}: {count} separated steps with measurable impulse, {depth:.6f} mm maximum pre-step overlap")
