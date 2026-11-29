"""Split manifest with hash verification and role resolution.

v2 roles: `vorlauf`, `suche`, `final_hidden`, `companion`. `final_hidden` trains on `rollen.train_hidden` and observes
nothing; its `test` (hidden videos) is informational only and never used to build frames here. `companion` runs one
training per fold (`train=fold.train_final`, `observe=[]`). The public manifest redacts the frame lists of private videos.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


class ManifestError(Exception):
    """Hash mismatch or integrity violation of the split manifest."""


# Published manifest and its checksum file; `load_manifest()` verifies both against these hashes.
# The public manifest reduces private videos to {root, redacted} and carries no private checksum lines.
MANIFEST_SHA256_V2_PUBLIC = "32d0fc9baf86c60c6d4d408857b07ee3b9dc31aba33096916da401386ca7329e"
CHECKSUMS_SHA256_V2_PUBLIC = "4494e0e546a4dd1fadc447b95023c9790727cf136de2292e27d1985148229079"

_KNOWN_MANIFEST_CHECKSUMS = {
    MANIFEST_SHA256_V2_PUBLIC: CHECKSUMS_SHA256_V2_PUBLIC,
}


@dataclass(frozen=True)
class Manifest:
    """In-memory split manifest (raw, unfiltered)."""

    raw: dict
    path: Path


@dataclass(frozen=True)
class Roles:
    train: list[str]
    observe: list[str]
    # Informational only (final_hidden: rollen.test_hidden; companion: fold.test); never used to build frames.
    # Empty for vorlauf/suche.
    test: list[str] = field(default_factory=list)


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: str | Path, checksums_path: str | Path) -> Manifest:
    """Load the split manifest and verify it against the known hash pair.

    Also checks that the manifest references the checksum file by its actual hash (`inhaltspruefsummen.sha256`).

    Raises:
        ManifestError: unknown manifest hash, checksum hash mismatch, or a referenced checksum hash that does
            not match the file.
    """
    path = Path(path)
    checksums_path = Path(checksums_path)

    manifest_hash = _sha256_of_file(path)
    expected_checksums_hash = _KNOWN_MANIFEST_CHECKSUMS.get(manifest_hash)
    if expected_checksums_hash is None:
        raise ManifestError(
            f"Manifest hash mismatch: {manifest_hash} ({path}) is none of the known "
            f"manifest hashes ({sorted(_KNOWN_MANIFEST_CHECKSUMS)})."
        )

    checksums_hash = _sha256_of_file(checksums_path)
    if checksums_hash != expected_checksums_hash:
        raise ManifestError(
            f"Checksum hash mismatch: expected {expected_checksums_hash}, found "
            f"{checksums_hash} ({checksums_path})."
        )

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    referenced = raw.get("inhaltspruefsummen", {}).get("sha256")
    if referenced != checksums_hash:
        raise ManifestError(
            f"Manifest references checksum hash {referenced!r}, actual file hash is {checksums_hash!r}."
        )

    return Manifest(raw=raw, path=path)


def allowed_video_ids(manifest: Manifest) -> frozenset:
    """All video ids allowed in the manifest: the keys of the `videos` block (public and private population)."""
    return frozenset(manifest.raw["videos"].keys())


def frames_for(manifest: Manifest, videos: list[str]) -> list[tuple[str, str]]:
    """List of (video, frame_id) for the given videos (manifest.videos.*.frames)."""
    out: list[tuple[str, str]] = []
    for video in videos:
        video_entry = manifest.raw["videos"].get(video)
        if video_entry is None:
            raise ManifestError(f"Video {video!r} not in the manifest (videos block).")
        if video_entry.get("redacted") or "frames" not in video_entry:
            raise ManifestError(f"frame list for {video} is withheld in the public manifest")
        for frame_id in video_entry["frames"]:
            out.append((video, frame_id))
    return out


def roles(manifest: Manifest, role: str, fold: str | None = None) -> Roles:
    """Train/observe/(informational) test videos per role.

    vorlauf:      train = rollen.vorlauf.train, observe = rollen.vorlauf.observe (inner validation video).
    suche:        train = rollen.train_hidden - rollen.inner_val, observe = rollen.inner_val (kept separate from
                  vorlauf so both stay independently derivable).
    final_hidden: train = rollen.train_hidden, observe = [] (no intermediate evaluation); `test` =
                  rollen.test_hidden, informational only.
    companion:    train = fold.train_final, observe = [] (one run per fold); `test` = fold.test, informational only.

    `fold` is only valid for `companion`.

    Raises:
        ManifestError: unknown role, fold set for a fold-less role, missing fold for companion, or unknown fold.
    """
    rollen = manifest.raw["rollen"]

    if role in ("vorlauf", "suche", "final_hidden") and fold is not None:
        raise ManifestError(
            f"role={role!r} expects fold=None (data.fold is only for role=companion)."
        )

    if role == "vorlauf":
        v = rollen["vorlauf"]
        return Roles(train=list(v["train"]), observe=list(v["observe"]), test=[])

    if role == "suche":
        train_hidden = set(rollen["train_hidden"])
        inner_val = list(rollen["inner_val"])
        train = sorted(train_hidden - set(inner_val))
        return Roles(train=train, observe=list(inner_val), test=[])

    if role == "final_hidden":
        return Roles(
            train=list(rollen["train_hidden"]),
            observe=[],
            test=list(rollen["test_hidden"]),
        )

    if role == "companion":
        if fold is None:
            raise ManifestError("role='companion' needs a fold (data.fold must not be null).")
        fold_entry = next((f for f in rollen["companion_folds"] if f["id"] == fold), None)
        if fold_entry is None:
            raise ManifestError(f"Fold {fold!r} not in rollen.companion_folds.")
        return Roles(train=list(fold_entry["train_final"]), observe=[], test=list(fold_entry["test"]))

    raise ManifestError(f"Unknown role={role!r} (expected vorlauf|suche|final_hidden|companion).")


def assert_integrity(manifest: Manifest) -> None:
    """Check the manifest invariants.

    - test_hidden and train_hidden are disjoint; inner_val is a subset of train_hidden
    - hidden test videos appear in no other role (not in vorlauf, not in any companion fold)
    - video_13 is never a test video; excluded videos appear in no role
    - companion folds are consistent (one test video per fold, each test video exactly once)
    - every video id named in a role belongs to the population (`videos` block)

    Raises:
        ManifestError: on any violation, naming the offending entry.
    """
    rollen = manifest.raw["rollen"]
    train_hidden = set(rollen["train_hidden"])
    test_hidden = set(rollen["test_hidden"])
    inner_val = set(rollen["inner_val"])
    vorlauf = rollen["vorlauf"]
    companion_folds = rollen["companion_folds"]
    ausgeschlossen = set(rollen["ausgeschlossen"]["videos"])

    if test_hidden & train_hidden:
        raise ManifestError(
            f"test_hidden ∩ train_hidden != ∅: {sorted(test_hidden & train_hidden)}"
        )

    if not inner_val <= train_hidden:
        raise ManifestError(
            f"inner_val is not a subset of train_hidden: {sorted(inner_val - train_hidden)}"
        )

    vorlauf_videos = set(vorlauf["train"]) | set(vorlauf["observe"])
    if test_hidden & vorlauf_videos:
        raise ManifestError(
            f"hidden test video(s) in rollen.vorlauf: {sorted(test_hidden & vorlauf_videos)}"
        )

    def _fold_videos(fold: dict) -> set:
        return (
            set(fold["test"]) | set(fold["train_final"])
            | set(fold["train_suche"]) | set(fold["innere_validierung"])
        )

    for fold in companion_folds:
        hit = test_hidden & _fold_videos(fold)
        if hit:
            raise ManifestError(f"{fold['id']}: hidden test video(s) in companion fold: {sorted(hit)}")

    if "video_13" in test_hidden:
        raise ManifestError("video_13 is in rollen.test_hidden but must never be a test video.")
    for fold in companion_folds:
        if "video_13" in fold["test"]:
            raise ManifestError(f"{fold['id']}: video_13 is a test video but must never be one.")

    alle_rollen_videos = set(train_hidden) | set(test_hidden) | vorlauf_videos
    for fold in companion_folds:
        alle_rollen_videos |= _fold_videos(fold)
    verletzung = ausgeschlossen & alle_rollen_videos
    if verletzung:
        raise ManifestError(
            f"excluded video(s) appear in a role: {sorted(verletzung)}"
        )

    seen_tests: list[str] = []
    for fold in companion_folds:
        fold_id = fold["id"]
        test = set(fold["test"])
        train_final = set(fold["train_final"])
        innere_val = set(fold["innere_validierung"])
        train_suche = set(fold["train_suche"])

        if test & train_final:
            raise ManifestError(f"{fold_id}: test ∩ train_final != ∅ ({sorted(test & train_final)})")
        if not innere_val <= train_final:
            raise ManifestError(f"{fold_id}: innere_validierung is not a subset of train_final")
        if innere_val & test:
            raise ManifestError(f"{fold_id}: innere_validierung ∩ test != ∅")
        if train_suche != (train_final - innere_val):
            raise ManifestError(
                f"{fold_id}: train_suche != train_final − innere_validierung "
                f"({sorted(train_suche)} != {sorted(train_final - innere_val)})"
            )
        if len(test) != 1:
            raise ManifestError(f"{fold_id}: test must contain exactly one video, has {sorted(test)}")

        seen_tests.extend(test)

    if len(seen_tests) != len(set(seen_tests)):
        raise ManifestError(f"A video is the test video of more than one companion fold: {sorted(seen_tests)}")

    population_ids = allowed_video_ids(manifest)
    referenced = set(train_hidden) | set(test_hidden) | vorlauf_videos | set(ausgeschlossen)
    for fold in companion_folds:
        referenced |= _fold_videos(fold)
    unbekannt = referenced - population_ids
    if unbekannt:
        raise ManifestError(f"Roles name video ids outside the population: {sorted(unbekannt)}")
