# Labelling rules

These rules apply to every label in the project, whether a model or a person
produced it. They were agreed on 2026-12-20 for the Shrimp Stream footage and
should be revisited when the real tank's footage arrives.

## Classes

Two classes are trained:

- `shrimp`: any live shrimp, whatever its colour or size.
- `fish`: any live fish. In the Shrimp Stream footage these are a few small
  striped fish standing in for medaka.

Everything else (snails, plants, rocks, decor, food) is left unlabelled, so a
detector learns it as background. A further class is added only if the trial
shows that one kind of object causes a meaningful share of false positives.

During auto-labelling the labeller is also prompted for `snail`. Snail masks
are used only to flag shrimp or fish labels that overlap them; they are not
training labels.

## What is recorded for each animal in each frame

- A bounding box around the visible part.
- A mask of the visible part only. Hidden parts are not guessed.
- The class.
- The centroid of the mask: the approximate centre of mass of the visible part.
- A track ID, in validation and test clips only. Training frames carry no IDs.
- `source`: `auto` (from a model) or `human` (checked by a person).

A fully hidden animal has no box and no mask in that frame.

## Identity

- An ID belongs to one animal for the length of one clip. IDs are not carried
  between clips.
- An ID persists through an occlusion when a person watching the clip can
  follow the animal through it.
- When a person cannot tell which animal reappeared, the reappearing animal
  gets a new ID and the break is marked `ambiguous`. Ambiguous breaks are not
  counted as tracker errors.

## Regions that are not scored

Detections inside these regions count neither for nor against a model:

- The stream's logo and clock overlays.
- Moulted shrimp shells.
- Animals smaller than about 16 px on their longer side at 3840x2160.
- Animals too blurred or distant for a person to classify.

## Reflections

Reflections of animals in the glass or the water surface are never labelled as
`shrimp` or `fish`.

- In training frames they are left unlabelled.
- In human-checked frames each one is marked with a `reflection` tag. Unlike
  the unscored regions above, a detection on a reflection is counted, and
  reported as its own number.

## Storage

Labels are stored as one COCO-style JSON file per clip, with run-length-encoded
masks and `track_id`, `frame_index` and `source` on each annotation. YOLO
segmentation files (for training) and MOTChallenge files (for tracking scores)
are generated from it. Human-checked labels are committed to this repository;
auto-labels are regenerated from the commit and model that produced them.
