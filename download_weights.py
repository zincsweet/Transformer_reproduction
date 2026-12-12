"""Fetch the pretrained backbones used by the two flower classifiers."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "vit": (
        "ViT_example/GitHub_resource/vit_base_patch16_224_in21k.pth",
        "https://github.com/rwightman/pytorch-image-models/releases/download/"
        "v0.1-vitjx/jx_vit_base_patch16_224_in21k-e5005f0a.pth",
        "e5005f0a7a836470c1dbd39d848eabf0a5b1d8f9a066aa46e6ff00261db44cb5",
    ),
    "swin": (
        "Swin_Transformer_example/swin_transformer/swin_tiny_patch4_window7_224.pth",
        "https://github.com/SwinTransformer/storage/releases/download/"
        "v1.0.0/swin_tiny_patch4_window7_224.pth",
        "9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3",
    ),
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}. Check the file before retrying.")


def prepare(name):
    relative, url, expected = WEIGHTS[name]
    target = ROOT / relative
    if target.exists():
        verify(target, expected)
        print(f"Already verified: {relative}")
        return
    print(f"Downloading {name} from {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        with urlopen(url, timeout=90) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify(temp, expected)
        temp.rename(target)
    print(f"Verified: {relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*WEIGHTS, "all"], nargs="?", default="all")
    model = parser.parse_args().model
    for name in WEIGHTS if model == "all" else [model]:
        prepare(name)
