"""Split integrity for the published manifest (hidden test videos, roles, folds)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from frozen_backbones.data.splits import (
    Manifest,
    ManifestError,
    allowed_video_ids,
    assert_integrity,
    frames_for,
    load_manifest,
    roles,
)


_MODULE_DIR = Path(__file__).resolve().parent.parent
_SPLITS_DIR = _MODULE_DIR / "splits"
_MANIFEST_PATH = _SPLITS_DIR / "phakir_hidden_v2.json"
_CHECKSUMS_PATH = _SPLITS_DIR / "phakir_hidden_v2.sha256"
_DEFAULTS_PATH = _MODULE_DIR / "conf" / "defaults.yaml"

_COMPANION_FOLD_IDS = ["fold_v01", "fold_v02", "fold_v03", "fold_v04", "fold_v05", "fold_v07"]
_HEIDELBERG = {"video_11", "video_12"}
_HIDDEN = {"video_06", "video_08", "video_09", "video_14"}


# ─── Manifest-Hash ──────────────────────────────────────────────────────────


def test_load_manifest_verifies_hash():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    assert m.raw["schema"] == "phakir-baseline-split-manifest/2"


def test_load_manifest_rejects_tampered_manifest(tmp_path):
    tampered = tmp_path / "tampered.json"
    tampered.write_text(_MANIFEST_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(tampered, _CHECKSUMS_PATH)


def test_load_manifest_rejects_tampered_checksums(tmp_path):
    tampered = tmp_path / "tampered.sha256"
    tampered.write_text(_CHECKSUMS_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(_MANIFEST_PATH, tampered)


def test_load_manifest_rejects_unknown_manifest_hash(tmp_path):
    """A manifest whose hash matches no known pair is rejected."""
    fremd = tmp_path / "fremd.json"
    fremd.write_text('{"schema": "phakir-baseline-split-manifest/99"}', encoding="utf-8")
    fremd_checksums = tmp_path / "fremd.sha256"
    fremd_checksums.write_text("", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(fremd, fremd_checksums)


# ─── Integrität (v2) ────────────────────────────────────────────────────────


def test_assert_integrity_passes_on_real_manifest():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    assert_integrity(m)  # darf nicht werfen


def test_heidelberg_excluded_from_every_role():
    """video_11/video_12 appear only under `rollen.ausgeschlossen`, in none of the roles actually used."""
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    r = m.raw["rollen"]
    assert set(r["ausgeschlossen"]["videos"]) == _HEIDELBERG

    benutzt = set(r["train_hidden"]) | set(r["test_hidden"])
    benutzt |= set(r["vorlauf"]["train"]) | set(r["vorlauf"]["observe"])
    for fold in r["companion_folds"]:
        benutzt |= set(fold["test"]) | set(fold["train_final"])
        benutzt |= set(fold["train_suche"]) | set(fold["innere_validierung"])
    assert not (_HEIDELBERG & benutzt), f"Heidelberg in einer Rolle: {_HEIDELBERG & benutzt}"


def test_hidden_videos_appear_only_in_test_hidden():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    r = m.raw["rollen"]
    assert set(r["test_hidden"]) == _HIDDEN

    andere = set(r["train_hidden"]) | set(r["vorlauf"]["train"]) | set(r["vorlauf"]["observe"])
    for fold in r["companion_folds"]:
        andere |= set(fold["test"]) | set(fold["train_final"])
        andere |= set(fold["train_suche"]) | set(fold["innere_validierung"])
    assert not (_HIDDEN & andere), f"hidden-Video außerhalb test_hidden: {_HIDDEN & andere}"


def test_assert_integrity_catches_heidelberg_in_train_hidden():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["train_hidden"] = list(m.raw["rollen"]["train_hidden"]) + ["video_11"]
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_assert_integrity_catches_hidden_video_in_vorlauf():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["vorlauf"] = dict(m.raw["rollen"]["vorlauf"])
    broken["rollen"]["vorlauf"]["train"] = list(m.raw["rollen"]["vorlauf"]["train"]) + ["video_06"]
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_assert_integrity_catches_video13_as_companion_test():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["companion_folds"] = [dict(f) for f in m.raw["rollen"]["companion_folds"]]
    broken["rollen"]["companion_folds"][0]["test"] = ["video_13"]
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_assert_integrity_catches_video13_as_hidden_test():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["test_hidden"] = list(m.raw["rollen"]["test_hidden"]) + ["video_13"]
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_assert_integrity_catches_test_train_overlap_in_companion_fold():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["companion_folds"] = [dict(f) for f in m.raw["rollen"]["companion_folds"]]
    fold0 = dict(broken["rollen"]["companion_folds"][0])
    fold0["train_final"] = list(fold0["train_final"]) + list(fold0["test"])
    broken["rollen"]["companion_folds"][0] = fold0
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_assert_integrity_catches_unknown_video_id():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    broken = dict(m.raw)
    broken["rollen"] = dict(m.raw["rollen"])
    broken["rollen"]["test_hidden"] = list(m.raw["rollen"]["test_hidden"]) + ["video_99"]
    with pytest.raises(ManifestError):
        assert_integrity(Manifest(raw=broken, path=m.path))


def test_each_companion_fold_has_exactly_one_test_video_and_all_are_covered():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    seen = []
    for fold in m.raw["rollen"]["companion_folds"]:
        assert len(fold["test"]) == 1
        seen.extend(fold["test"])
    assert sorted(seen) == sorted(["video_01", "video_02", "video_03", "video_04", "video_05", "video_07"])
    assert {fold["id"] for fold in m.raw["rollen"]["companion_folds"]} == set(_COMPANION_FOLD_IDS)


def test_v13_never_companion_test_video():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    for fold in m.raw["rollen"]["companion_folds"]:
        assert "video_13" not in fold["test"]


def test_allowed_video_ids_is_full_population():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    ids = allowed_video_ids(m)
    assert len(ids) == 13
    assert ids == frozenset(m.raw["videos"].keys())
    assert _HEIDELBERG <= ids  # Heidelberg ist Teil der POPULATION, nur keiner Rolle


# ─── roles() je Rolle ───────────────────────────────────────────────────────


def test_roles_vorlauf():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    r = roles(m, "vorlauf", fold=None)
    assert sorted(r.train) == sorted(["video_01", "video_02", "video_03", "video_04", "video_05", "video_13"])
    assert r.observe == ["video_07"]
    assert r.test == []


def test_roles_suche():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    r = roles(m, "suche", fold=None)
    assert sorted(r.train) == sorted(["video_01", "video_02", "video_03", "video_04", "video_05", "video_13"])
    assert r.observe == ["video_07"]
    assert r.test == []
    assert not (set(r.train) & set(r.observe))


def test_roles_final_hidden():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    r = roles(m, "final_hidden", fold=None)
    assert sorted(r.train) == sorted(
        ["video_01", "video_02", "video_03", "video_04", "video_05", "video_07", "video_13"]
    )
    assert r.observe == []
    assert sorted(r.test) == sorted(["video_06", "video_08", "video_09", "video_14"])


@pytest.mark.parametrize("fold_id", _COMPANION_FOLD_IDS)
def test_roles_companion_per_fold(fold_id):
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    fold_entry = next(f for f in m.raw["rollen"]["companion_folds"] if f["id"] == fold_id)

    r = roles(m, "companion", fold=fold_id)
    assert sorted(r.train) == sorted(fold_entry["train_final"])
    assert r.observe == []
    assert sorted(r.test) == sorted(fold_entry["test"])
    assert not (set(r.train) & set(r.test))
    assert "video_11" not in r.train  # Heidelberg auch im Public-Begleiter raus


def test_roles_rejects_fold_for_vorlauf_suche_final_hidden():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    for role in ("vorlauf", "suche", "final_hidden"):
        with pytest.raises(ManifestError):
            roles(m, role, fold="fold_v01")


def test_roles_rejects_missing_fold_for_companion():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    with pytest.raises(ManifestError):
        roles(m, "companion", fold=None)


def test_roles_rejects_unknown_fold_for_companion():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    with pytest.raises(ManifestError):
        roles(m, "companion", fold="fold_v99")


def test_roles_rejects_unknown_role():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    with pytest.raises(ManifestError):
        roles(m, "unbekannt", fold=None)


# ─── frames_for() ───────────────────────────────────────────────────────────


def test_frames_for_returns_all_frames_of_requested_videos():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    pairs = frames_for(m, ["video_11"])
    assert len(pairs) == m.raw["videos"]["video_11"]["n_population"]
    assert all(video == "video_11" for video, _ in pairs)


def test_frames_for_withholds_private_videos():
    """Private videos are redacted in the public manifest: no frame list."""
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    for video in ("video_06", "video_08", "video_09", "video_12", "video_14"):
        assert m.raw["videos"][video]["redacted"] is True
        with pytest.raises(ManifestError, match="withheld"):
            frames_for(m, [video])


def test_frames_for_training_roles_use_public_videos_only():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    for role in ("vorlauf", "suche", "final_hidden"):
        r = roles(m, role, fold=None)
        assert frames_for(m, r.train + r.observe)
    assert set(roles(m, "final_hidden", fold=None).test) == _HIDDEN


def test_public_manifest_has_no_private_checksum_lines():
    assert "private/" not in _CHECKSUMS_PATH.read_text(encoding="utf-8")


def test_frames_for_rejects_unknown_video():
    m = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    with pytest.raises(ManifestError):
        frames_for(m, ["video_99"])




def _evaluated_classes_from_defaults() -> list[int]:
    with open(_DEFAULTS_PATH, encoding="utf-8") as f:
        defaults = yaml.safe_load(f)
    return list(defaults["data"]["evaluated_classes"])


def test_evaluated_classes_has_all_19_entries():
    evaluated = _evaluated_classes_from_defaults()
    assert sorted(evaluated) == list(range(1, 20))
    assert len(set(evaluated)) == 19


def test_hook_clamp_is_now_among_evaluated_classes():
    """With all 19 classes evaluated, hook clamp (palette id 11) is back in; classes without GT in a video give NaN."""
    evaluated = _evaluated_classes_from_defaults()
    assert 11 in evaluated
