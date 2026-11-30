"""Load one release-bound IKEA scene and its original mechanism and scoring code."""
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys

from scripts.roboarc_lite.dependencies import use_ikea_compiler
from scripts.roboarc_lite.native.ikea import release_limits

TASKS = ("ikea365", "kyrre", "stegesund", "svallet")


def short_name(name):
    name = name.removeprefix("roboarc-").removeprefix("ikea-").removesuffix("-i00")
    if name not in TASKS:
        raise ValueError(f"Unknown IKEA-Lite task {name!r}")
    return name


def file_sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


@contextmanager
def scene_imports(directory, verifier):
    # Each release directory uses the same unqualified module names. Retain its
    # own module objects but restore the caller's namespace after construction.
    names = {p.stem for p in directory.glob("*.py")} | {"rcb_ikea"}
    old = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    paths = list(sys.path)
    sys.path[:0] = [str(directory), str(verifier)]
    try:
        yield names
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(old)
        sys.path[:] = paths


class ReleaseScene:
    def __init__(self, name, scenes, roboarc):
        self.name = short_name(name)
        use_ikea_compiler(scenes)
        self.directory = Path(scenes).resolve() / self.name
        self.package = Path(roboarc).resolve() / "tasks" / f"roboarc-ikea-{self.name}-i00-privileged"
        verifier = self.package / "tests"
        self.binding = json.loads((verifier / "runtime_binding.json").read_text())
        for filename, expected in self.binding["scene_files"].items():
            path = self.directory / filename
            if not path.is_file() or file_sha(path) != expected:
                raise ValueError(f"File does not match released scene binding: {path}")
        with scene_imports(self.directory, verifier) as names:
            self.verifier = importlib.import_module("rcb_ikea")
            self.seed = self.verifier.Session(self.name, str(self.directory))
            self.modules = [sys.modules[n] for n in names if n in sys.modules]
        self.model = self.seed.model
        self.source_state_sha = self.seed.state_sha()
        if self.source_state_sha != self.binding["initial_state_sha256"]:
            raise ValueError(f"The compiled home state differs from the release for {self.name}. "
                             "Use the matching MuJoCo model compiler from the pinned IKEA image.")
        self.home = {k:getattr(self.seed.data, k).copy() for k in ("qpos", "qvel", "ctrl", "eq_active", "xfrc_applied")}
        self.home["warnings"] = [(int(w.number), int(w.lastinfo)) for w in self.seed.data.warning]
        self.source = self.seed.S
        self.task = self.source.task
        self.acts = tuple(self.seed.actuators)
        if self.acts != tuple(self.binding["actuators"]):
            raise ValueError("Bound actuator order differs from compiled model")
        self.reference = self.package / "solution/trajectory.npz"
        grader_args = release_limits(verifier)
        self.max_rows = int(grader_args[grader_args.index("--max-rows") + 1])

    def read_actions(self, path=None):
        return self.verifier.load_trajectory(str(path or self.reference), self.model.nu,
                                             self.model.opt.timestep, max_rows=self.max_rows)
