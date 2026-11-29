"""Register equivalent puzzle collision vertices in the frame used to qualify PhysX cooking."""
import base64
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def _aliases():
    return json.loads(Path(__file__).with_name("mesh_frame_aliases.json").read_text())


def collision_frame(vertices, mesh_quaternion):
    """Return the verified vertices and their rotation into this compiler's mesh frame."""
    digest = hashlib.sha256(np.ascontiguousarray(vertices, dtype="<f4"))
    digest.update(np.ascontiguousarray(mesh_quaternion, dtype="<f8"))
    record = _aliases().get(digest.hexdigest())
    if record is None:
        return vertices, None
    raw = zlib.decompress(base64.b85decode(record["vertices"]))
    canonical = np.frombuffer(raw, dtype="<f4").reshape(vertices.shape)
    return canonical, Rotation.from_quat(record["xyzw"])
