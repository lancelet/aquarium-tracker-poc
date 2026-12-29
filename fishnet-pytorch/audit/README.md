# Marks for the check by eye

`marks/` holds where the fish are in eight real frames (two from each validation and test clip), written down from
full-size tiles made by `python -m fishnet.audit tiles` at commit c5d3b78. Each frame was marked by a separate
Claude agent that saw only that frame's tiles, on 29 December 2026, before any network had been trained on labels.
No person has checked them. `clear` is false where the marker was unsure it was a fish or most of it was hidden.
They are a rough reference for `python -m fishnet.audit score`, not ground truth.
