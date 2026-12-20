"""Aquarium tracker POC: auto-labelling, rendering and (later) training code."""

# Class names in prompt order. shrimp and fish are trained classes; snail is
# prompted only so that overlapping labels can be flagged (docs/labelling-rules.md).
CLASSES = ["shrimp", "fish", "snail"]
