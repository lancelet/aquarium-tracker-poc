# Labelling rules

These rules apply to every label in the project. They were first agreed on
2026-12-20 for the Shrimp Stream footage and revised on 2026-12-25 for the
initial trial: medaka only, filmed from above, labelled by hand. They should
be revisited when the real tank's footage arrives.

## Scope of the initial trial

- Footage is top-down video of medaka in a small outdoor tub (see
  `footage/sources.tsv`).
- A person marks every animal. Software may outline an animal from the
  person's mark and follow it through later frames, but a person checks the
  result. No label is produced by a detector alone.
- Shrimp are out of scope for now. They return as a class in a later trial.

## Classes

One class is labelled:

- `medaka`: any live medaka, whatever its colour or size, fry included.

Everything else (plants, pots, gravel, snails, food, bubbles, debris) is left
unlabelled, so a detector learns it as background. A further class is added
only if the trial shows that one kind of object causes a meaningful share of
false positives.

## What is recorded for each animal in each frame

- A bounding box around the visible part.
- A mask of the visible part only. Hidden parts are not guessed: a fish
  partly under a leaf is outlined only where it can be seen.
- The class.
- The centroid of the mask: the approximate centre of mass of the visible part.
- A track ID.
- `source`: `human`.

A fully hidden animal has no box and no mask in that frame.

## Identity

- An ID belongs to one animal for the length of one clip. IDs are not carried
  between clips.
- An ID persists through an occlusion when a person watching the clip can
  follow the animal through it.
- When a person cannot tell which animal reappeared, the reappearing animal
  gets a new ID and the break is marked `ambiguous`. Ambiguous breaks are not
  counted as tracker errors.
- An animal that leaves the frame and comes back is treated the same way: it
  keeps its ID only if a person can tell it is the same animal.

## Regions that are not scored

Detections inside these regions count neither for nor against a model:

- Any logo, clock or caption overlaid on the footage.
- Animals smaller than about 16 px on their longer side at 3840x2160.
- Animals too blurred, deep or distant for a person to be sure they are medaka.

## Reflections

Reflections of animals in the water surface or in the side of the container
are never labelled as `medaka`. Each one is marked with a `reflection` tag.
Unlike the unscored regions above, a detection on a reflection is counted,
and reported as its own number.

## Storage

Labels are stored as one COCO-style JSON file per clip, with run-length-encoded
masks and `track_id`, `frame_index` and `source` on each annotation. YOLO
segmentation files (for training) and MOTChallenge files (for tracking scores)
are generated from it. Labels are committed to this repository.
