"""Drawing helpers shared by the trial overlays and the video renderer."""

import cv2

# RGB. Chosen to stand out against blue shrimp and green and red plants.
CLASS_COLOURS = [(255, 225, 0), (255, 0, 255), (255, 255, 255)]


def draw_boxes(image, det, class_names, min_score=0.0, thickness=3):
    """Return a copy of an RGB image with class-coloured boxes and scores."""
    out = image.copy()
    for box, score, label in zip(det["boxes"], det["scores"], det["labels"]):
        if score < min_score:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        colour = CLASS_COLOURS[int(label) % len(CLASS_COLOURS)]
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, thickness)
        text = f"{class_names[int(label)]} {score:.2f}"
        cv2.putText(out, text, (x0, max(y0 - 8, 24)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, text, (x0, max(y0 - 8, 24)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, colour, 2, cv2.LINE_AA)
    return out
