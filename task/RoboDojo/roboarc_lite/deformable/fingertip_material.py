"""Set and verify the native opposed-finger friction flag when PhysX creates the shapes."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import tempfile
import zipfile

from omni.physx import get_physx_interface
from pxr import PhysicsSchemaTools


SDK_ARCHIVE = Path(__file__).resolve().parents[4] / "scripts/roboarc_lite/examples/corrected/blanket-fold-04-materials.zip"
SDK_FILES = {
    "read_material.so": "d6375763bfceb252e79018ab2f34b8f07dc4aa9afb029baf61360f7d74955c85",
    "set_material.so": "6417eec6cd478385cfe808d6f2ebff97bdbb2fd388c19fa3c1879ec2ac4527d5",
}
DISABLE_STRONG_FRICTION = 2


@lru_cache(maxsize=1)
def _material_functions():
    # The file-backed handles stay valid after dlopen; each library uses Kit's loaded PhysX interface.
    libraries = {}
    with tempfile.TemporaryDirectory(prefix="roboarc-fingertip-") as folder, zipfile.ZipFile(SDK_ARCHIVE) as archive:
        for name, expected in SDK_FILES.items():
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected fingertip material SDK library {name}")
            path = Path(folder) / name
            path.write_bytes(data)
            libraries[name] = ctypes.CDLL(str(path))
    flags = ctypes.POINTER(ctypes.c_uint)
    read = libraries["read_material.so"].read_friction_material
    read.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), flags, ctypes.POINTER(ctypes.c_float)]
    read.restype = ctypes.c_int
    write = libraries["set_material.so"].set_friction_memory
    write.argtypes = [ctypes.c_uint64, ctypes.c_int, flags, flags]
    write.restype = ctypes.c_int
    return read, write


class OpposedFingertipMaterial:
    def __init__(self, env):
        self.author = env.author
        self.paths = {path for path in self.author.shape_ids if path.endswith("_opposed")}
        if not self.paths or not env.opposed_pad_pairs:
            raise ValueError("Missing isolated ALOHA opposed-finger shapes")
        self.handles = {}
        self.interface = get_physx_interface()
        self.subscription = None
        self.pending = False
        self.readback = None

    def _created(self, prim, handle, kind):
        if kind == 3:
            self.handles[str(PhysicsSchemaTools.intToSdfPath(prim))] = int(handle)

    def _destroyed(self, prim, handle, kind):
        if kind == 3:
            path = str(PhysicsSchemaTools.intToSdfPath(prim))
            if self.handles.get(path) == handle:
                self.handles.pop(path)

    def watch(self):
        self.close()
        self.subscription = self.interface.subscribe_object_changed_notifications(
            self._created, self._destroyed, self.handles.clear, False
        )
        self.pending = True

    def close(self):
        if self.subscription is not None:
            self.interface.unsubscribe_object_change_notifications(self.subscription)
            self.subscription = None
        self.handles.clear()
        self.pending = False

    def configure(self):
        read, write = _material_functions()

        def properties(path):
            identity = ctypes.c_uint64()
            flags = ctypes.c_uint()
            coefficients = (ctypes.c_float * 2)()
            if read(self.handles[path], ctypes.byref(identity), ctypes.byref(flags), coefficients):
                raise RuntimeError(f"Could not read the native contact material on {path}")
            return identity.value, flags.value, tuple(coefficients)

        try:
            before = {p: properties(p) for p in self.author.shape_ids.keys() & self.handles.keys()}
            if not self.paths <= before.keys():
                raise RuntimeError("PhysX did not register all opposed fingertip shapes")
            selected = {before[p][0] for p in self.paths}
            if any(info[0] in selected for p, info in before.items() if p not in self.paths):
                raise RuntimeError("An ordinary shape shares the opposed-fingertip material")
            for path in sorted(self.paths):
                old, new = ctypes.c_uint(), ctypes.c_uint()
                if write(self.handles[path], 0, ctypes.byref(old), ctypes.byref(new)):
                    raise RuntimeError(f"Could not set the opposed-finger friction flag on {path}")
            after = {p: properties(p) for p in before}
            for path, (identity, flags, coefficients) in before.items():
                expected = flags | DISABLE_STRONG_FRICTION if path in self.paths else flags
                if after[path] != (identity, expected, coefficients):
                    raise RuntimeError(f"Unexpected PhysX material change on {path}")
            self.readback = {
                "measured_shapes": len(before),
                "opposed": {
                    p: {"flags": after[p][1], "static_dynamic_friction": after[p][2]} for p in sorted(self.paths)
                },
            }
        finally:
            self.close()
