"""Immutable inputs for the ML-03 grounding experiment."""

MODEL = "vikhyatk/moondream2"
MODEL_SHA = "9a7d4024050840e001defacec2b00727e89149e6"
TOKENIZER = "moondream/starmie-v1"
TOKENIZER_SHA = "35192e10a54e36eabe0a7cc57a2c1aab371cafc5"
PACK_SHA = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
GEOMETRY_SHA = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
CAMERAS = ("wrist", "left", "right")
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"
REMOTE_MODEL = f"/experiments/moondream-grounding/{MODEL_SHA}"
