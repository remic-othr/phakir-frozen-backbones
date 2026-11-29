# Split manifest: provenance

`phakir_hidden_v2.json` defines which frames of PhaKIR are used in which role. It carries no
timestamp and is serialised deterministically (sorted keys, two-space indent, ASCII).

## Population rule

A frame belongs to the population if and only if a PNG with the same name exists under
`<root>/<video>/masks/`. The population is recomputed from the file system, not inherited from
an earlier split file. Annotation is every 25th frame (1 Hz at 25 fps) in every video.
Unannotated frames are neither listed nor hashed and play no role in the experiment.

## Files

| File | SHA-256 |
|---|---|
| `phakir_hidden_v2.json` | `32d0fc9baf86c60c6d4d408857b07ee3b9dc31aba33096916da401386ca7329e` |
| `phakir_hidden_v2.sha256` | `4494e0e546a4dd1fadc447b95023c9790727cf136de2292e27d1985148229079` |

## Design

Roles: `vorlauf`, `suche`, `final_hidden` (train on the public training videos, test on the
hidden videos, no intermediate evaluation) and `companion` (six public leave-one-video-out
folds). video_11 and video_12 (HeiChole) are excluded from every role because HeiChole is part
of the SurgeNetXL pretraining corpus.

## What is withheld

The five hidden test videos (06, 08, 09, 12, 14) are reduced to `{root: private, redacted: true}`:
frame lists, per-video frame counts and `population.n_gesamt` are removed. The `.sha256` file
covers only the public videos (image and mask of every population frame, path prefix
`public/`); `inhaltspruefsummen` in the manifest points to its hash. Consequently
`frames_for()` raises `ManifestError` for hidden videos, while the role lists (video names)
stay readable. Training roles use public videos only.

The version used internally for the experiments additionally contained the frame lists of the
hidden videos and therefore has a different hash; it is not part of this repository, and
`load_manifest` accepts only the files listed above.

The public data alone reproduce the checksum file; the hidden part cannot be rebuilt without
access to the hidden videos.
