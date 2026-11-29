"""Download and verify backbone weights.

Target paths equal `registry.weights` of each key, relative to --dest.
EndoViT is read from the `fm_weights` root, all others from `foundation_models`.

    python scripts/download_weights.py --dest /workspace/foundation_models --only dinov2_vits14_reg4_generic
    python scripts/download_weights.py --dest /workspace/foundation_models --verify

DINOv3 repositories are gated: accept the licence on the Hugging Face page and set HF_TOKEN.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


SUMS = Path(__file__).resolve().parents[1] / "weights" / "SHA256SUMS"


@dataclass(frozen=True)
class Source:
    relpath: str
    kind: str  # "hf" | "url" | "manual"
    where: str  # HF repo id, URL, or hint text
    registered_only: bool = False  # registered in the registry, not measured in the study


def _hf(relpath: str, repo: str, **kw: bool) -> Source:
    return Source(relpath, "hf", repo, **kw)


SOURCES: dict[str, Source] = {
    "mae_vitb16": Source(
        "mae_vitb16/mae_pretrain_vit_base.pth",
        "url",
        "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth",
    ),
    "endovit": _hf("endovit/pytorch_model.bin", "egeozsoy/EndoViT"),
    "dinov2_vitb14_generic": Source(
        "dinov2_vitb14_generic/dinov2_vitb14_pretrain.pth",
        "url",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    ),
    "dinov2_vits14_reg4_generic": _hf(
        "dinov2_reg4_generic/vits14/model.safetensors",
        "timm/vit_small_patch14_reg4_dinov2.lvd142m",
    ),
    "dinov2_vitb14_reg4_generic": _hf(
        "dinov2_reg4_generic/vitb14/model.safetensors",
        "timm/vit_base_patch14_reg4_dinov2.lvd142m",
    ),
    "dinov2_vitl14_reg4_generic": _hf(
        "dinov2_reg4_generic/vitl14/model.safetensors",
        "timm/vit_large_patch14_reg4_dinov2.lvd142m",
    ),
    "dinov2_vitg14_reg4_generic": _hf(
        "dinov2_reg4_generic/vitg14/model.safetensors",
        "timm/vit_giant_patch14_reg4_dinov2.lvd142m",
        registered_only=True,
    ),
    "dinov3_vits16_generic": _hf(
        "dinov3_generic/vits16/model.safetensors", "facebook/dinov3-vits16-pretrain-lvd1689m"
    ),
    "dinov3_vitb16_generic": _hf(
        "dinov3_generic/vitb16/model.safetensors", "facebook/dinov3-vitb16-pretrain-lvd1689m"
    ),
    "dinov3_vitl16_generic": _hf(
        "dinov3_generic/vitl16/model.safetensors", "facebook/dinov3-vitl16-pretrain-lvd1689m"
    ),
    "dinov3_vith16plus_generic": _hf(
        "dinov3_generic/vith16plus/model.safetensors",
        "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        registered_only=True,
    ),
    "gastronet5m_dinov2_vitb14": Source(
        "gastronet5m_dinov2_vitb14/VITB_GastroNet-5M_DINOv2.pth",
        "manual",
        "No download. Obtain GastroNet-5M DINOv2 ViT-B/14 from the Theta Vision Cortex "
        "dataset-provider listing (cortex.thetavision.nl) and place it at the target path.",
    ),
}
for _key, _file in {
    "dinov2_vits14_surgenetxl": "DINOv2_ViTs14",
    "dinov2_vitb14_surgenetxl": "DINOv2_ViTb14",
    "dinov2_vitl14_surgenetxl": "DINOv2_ViTl14",
    "dinov3_vits16_surgenetxl": "DINOv3_ViTs16",
    "dinov3_vitb16_surgenetxl": "DINOv3_ViTb16",
    "dinov3_vitl16_surgenetxl": "DINOv3_ViTl16",
}.items():
    SOURCES[_key] = _hf(
        f"surgenetxl_dino_family/{_file}_size336_SurgeNetXL.pth", "rlpddejong/SurgeNetXL_DINOv1-v3"
    )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sums() -> dict[str, str]:
    sums = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            sums[rel.strip()] = digest
    return sums


def fetch_hf(repo: str, relpath: str, dest: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is required for this download: pip install huggingface_hub")
    target = dest / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        hf_hub_download(
            repo_id=repo,
            filename=target.name,
            local_dir=target.parent,
            token=os.environ.get("HF_TOKEN"),
        )
    except Exception as exc:
        hint = ""
        if repo.startswith("facebook/dinov3"):
            hint = " (gated repository: accept the licence on the model page and set HF_TOKEN)"
        sys.exit(f"download of {repo} failed: {exc}{hint}")


def fetch_url(url: str, relpath: str, dest: Path) -> None:
    target = dest / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=Path("weights"), help="target root directory")
    ap.add_argument("--only", help="comma-separated registry keys (default: all)")
    ap.add_argument("--verify", action="store_true", help="check files against weights/SHA256SUMS")
    ap.add_argument("--list", action="store_true", help="list keys and sources")
    args = ap.parse_args(argv)

    keys = list(SOURCES)
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        unknown = [k for k in keys if k not in SOURCES]
        if unknown:
            sys.exit(f"unknown keys: {unknown}. Known: {sorted(SOURCES)}")

    if args.list:
        for k in keys:
            s = SOURCES[k]
            tag = " (registered, not measured)" if s.registered_only else ""
            print(f"{k}\t{s.kind}\t{s.where}{tag}")
        return 0

    sums = load_sums()
    failed = 0
    for k in keys:
        s = SOURCES[k]
        target = args.dest / s.relpath
        if args.verify:
            if not target.is_file():
                print(f"not downloaded {k}: {s.relpath}")
                if s.kind != "manual":
                    failed += 1
            elif s.relpath not in sums:
                print(f"NO-SUM  {k}: {s.relpath}")
            elif sha256_of(target) != sums[s.relpath]:
                print(f"BAD     {k}: {s.relpath}")
                failed += 1
            else:
                print(f"OK      {k}")
            continue
        if s.kind == "manual":
            print(f"{k}: {s.where}")
            continue
        if target.is_file():
            print(f"{k}: present, skipped")
            continue
        print(f"{k}: downloading {s.where}")
        (fetch_hf if s.kind == "hf" else fetch_url)(s.where, s.relpath, args.dest)
        if s.relpath in sums and sha256_of(target) != sums[s.relpath]:
            print(f"{k}: checksum mismatch for {s.relpath}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
