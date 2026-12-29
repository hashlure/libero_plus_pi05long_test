"""Prepare a private LIBERO-Plus runtime and optionally fetch the Long policy."""
import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import stat
from urllib.request import urlopen
import zipfile

from .evaluate import CATALOG_SHA

REPO = "tsingzeyong/pi05_libero_long"
REVISION = "c25c7975bbd57c9fa4cafc6ab4e7cf9bfa482196"
ASSET_REPO = "RLinf/LIBERO-plus-assets"
ASSET_REVISION = "b7cad14720f5645fba6ec037ac7a1ca114ac6651"
ASSET_SHA = "c827de1454341f0b13f143f93d4f46f0ec9f7debde9f970669135974cea569ae"
LABEL_URL = ("https://raw.githubusercontent.com/sylvestf/LIBERO-plus/"
             "4976dc30028e805ff8094b55501d532c48fec182/libero/libero/benchmark/task_classification.json")
WRAPPER_SHA = "87699d69f5fe9233ca5c5160dca55390494bc75c3543fc108027be9301b97f4c"
EXTENSIONS = {".obj", ".png", ".xml", ".msh", ".mtl", ".stl", ".jpg", ".jpeg", ".json", ".exr", ".txt"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, dest):
    if digest(archive) != ASSET_SHA:
        raise ValueError("Wrong LIBERO-Plus assets.zip checksum")
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            path = Path(item.filename)
            if item.is_dir() or path.suffix.lower() not in EXTENSIONS:
                continue
            if (path.is_absolute() or ".." in path.parts or "\\" in item.filename
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError("Unsafe asset path")
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, out.open("wb") as target:
                shutil.copyfileobj(src, target)


def prepare(root, *, labels=None, assets_dir=None, archive=None):
    dist = distribution("rlinf-liberoplus")
    if dist.version != "0.1.5":
        raise ValueError("Install rlinf-liberoplus==0.1.5")
    root.mkdir(parents=True, exist_ok=True)
    target = root / "task_classification.json"
    if labels:
        data = labels.read_bytes()
    elif target.is_file():
        data = target.read_bytes()
    else:
        with urlopen(LABEL_URL, timeout=60) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != CATALOG_SHA:
        raise ValueError("Wrong classification file")
    target.write_bytes(data)
    package = root / "site/liberoplus"
    core = package / "liberoplus"
    dest = core / "assets"
    marker = root / "runtime.json"
    identity = dict(package=dist.version, assets=str(assets_dir.resolve()) if assets_dir else ASSET_SHA,
                    classification=CATALOG_SHA, root=str(root))
    if marker.is_file():
        if json.loads(marker.read_bytes()) != identity or not dest.is_dir():
            raise RuntimeError("Use a new runtime directory for different assets")
        return
    # Stage a private package because Plus resolves object meshes relative to __file__.
    src = Path(dist.locate_file("liberoplus"))
    shutil.copytree(src, package, dirs_exist_ok=True, ignore=shutil.ignore_patterns("assets", "__pycache__"))
    wrapper = core / "envs/env_wrapper.py"
    if digest(wrapper) != WRAPPER_SHA or wrapper.read_bytes().count(b"cv2.IMREAD_UNCHANGED)") != 1:
        raise ValueError("Unexpected Plus motion blur decoder")
    # Q16 ImageMagick may return 16-bit PNGs. Decode as 8-bit BGR before the RGB conversion.
    wrapper.write_bytes(wrapper.read_bytes().replace(b"cv2.IMREAD_UNCHANGED)", b"cv2.IMREAD_COLOR)"))
    if assets_dir:
        if dest.is_relative_to(assets_dir.resolve()):
            raise ValueError("Choose an external directory containing the extracted assets")
        shutil.copytree(assets_dir, dest, dirs_exist_ok=True)
    else:
        if archive is None:
            from huggingface_hub import hf_hub_download
            archive = Path(hf_hub_download(ASSET_REPO, "assets.zip", repo_type="dataset",
                                           revision=ASSET_REVISION))
        extract(archive, dest)
    if not all((dest / sub).is_dir() for sub in ("scenes", "stable_hope_objects", "textures")):
        raise ValueError("Expected the directory immediately containing scenes/ and textures/")
    cfg = dict(benchmark_root=core, assets=dest, bddl_files=core / "bddl_files",
               init_states=core / "init_files", datasets=root / "datasets")
    config = root / "config"
    config.mkdir(exist_ok=True)
    (config / "config.yaml").write_text(json.dumps(cfg, default=str, indent=2))
    marker.write_text(json.dumps(identity, indent=2))


def fetch_policy(path):
    from huggingface_hub import snapshot_download
    from .policy import FILES, verify_files
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(path),
                      allow_patterns=[*FILES, "README.md", "Notice.txt", "LICENSES/*", "SHA256SUMS"])
    verify_files(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification", type=Path, help="Use an existing pinned classification JSON")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assets-dir", type=Path, help="Copy previously extracted assets")
    source.add_argument("--archive", type=Path, help="Use the pinned assets.zip")
    parser.add_argument("--policy", action="store_true", help="Also fetch the policy and One-Shot weights")
    args = parser.parse_args()
    root = Path(os.environ["PLUS_HOME"]).resolve()
    prepare(root / "data/plus", labels=args.classification,
            assets_dir=args.assets_dir, archive=args.archive)
    print("PLUS_READY", root / "data/plus")
    if args.policy:
        release = root / "models/pi05_libero_long"
        fetch_policy(release)
        print("POLICY_READY", REPO, REVISION)


if __name__ == "__main__":
    main()
