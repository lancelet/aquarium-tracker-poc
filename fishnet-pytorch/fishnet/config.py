"""Numbers shared by packing, training and decoding."""

KEYPOINTS = ("snout", "eye_L", "eye_R", "mid", "tail_base", "tail_tip")
SKELETON = ((0, 1), (0, 2), (0, 3), (3, 4), (4, 5))
MIRROR = (0, 2, 1, 3, 4, 5)          # key-point order after the picture is mirrored: the eyes change sides

K_MAX = 32                           # fish slots per sequence in a batch (the sets have at most 24)

# flags.npy bits
IGNORE = 1        # partly covered: neither fish nor background for the mask loss
BODY = 2          # seen, and body rather than fin membrane
AMODAL = 4        # some fish covers this pixel, seen or hidden
FWD = 8           # flow to the next frame is known here
BWD = 16          # flow to the previous frame is known here
UV = 32           # body coordinates are known here
NO_CENTRE = 64    # set by the loader: leave out of the centre loss (a fish too hidden to ask for)

# centres_of_mass visibility
COM_OUT, COM_SCENE, COM_FISH, COM_SEEN = 0, 1, 2, 3

# network output channels, in order. FULL heads are per pixel; HALF heads, which vary smoothly over a fish, are one
# value per 2x2 pixels: the value at half-size position (i, j) is for the pixel (2i, 2j).
FULL = {"fish": 1, "body": 1, "amodal": 1, "centre": 1}
HALF = {"offset": 2, "flow": 4, "kpt": 12, "uv": 3, "attr": 5, "emb": 16}
# more per-pixel outputs of a network made with fins=True: fin membrane or not, and the motion (as flow) at full size
FULL_FINS = {"fin": 1, "motion": 4}
ALL_FULL = {**FULL, **FULL_FINS}
OFFSET_SCALE = 32.0                  # pixels per unit of the offset and key-point outputs
FLOW_SCALE = 4.0                     # pixels per frame per unit of the flow outputs
ATTRS = ("log_length", "sex", "girth_w", "girth_d", "depth")
LENGTH_REF_MM = 25.0

MEAN, STD = 0.45, 0.25               # input normalisation, all channels
