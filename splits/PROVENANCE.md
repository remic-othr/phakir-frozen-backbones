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
| `phakir_hidden_v2.json` | `b1c30331b27a5439fde733fe267fe0cfab3a18f8b668b780177efbb757ab217b` |
| `phakir_hidden_v2.sha256` | `4494e0e546a4dd1fadc447b95023c9790727cf136de2292e27d1985148229079` |

## Design

Roles: `suche`, `final_hidden` (train on the public training videos, test on the
hidden videos, no intermediate evaluation) and `companion` (six public leave-one-video-out
folds). video_11 and video_12 (HeiChole) are excluded from every role because HeiChole is part
of the SurgeNetXL pretraining corpus.

## What is withheld

The five hidden videos (06, 08, 09, 12, 14), of which 06, 08, 09 and 14 form the test set, are reduced to `{root: private, redacted: true}`:
frame lists, per-video frame counts and `population.n_gesamt` are removed. The `.sha256` file
covers only the public videos (image and mask of every population frame, path prefix
`public/`); `inhaltspruefsummen` in the manifest points to its hash. Consequently
`frames_for()` raises `ManifestError` for hidden videos, while the role lists (video names)
stay readable. Training roles use public videos only.

The internal version of the manifest also lists the hidden frames and therefore has a different hash; `load_manifest` accepts only the files listed above.

The public data alone reproduce the checksum file; the hidden part cannot be rebuilt without
access to the hidden videos.
