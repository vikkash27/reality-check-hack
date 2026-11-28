"""Frozen DEX-12 standalone ACT experiment."""

INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"
CAMERAS = ("wrist", "left", "right")
SIZE = (192, 108)
HORIZON = 8
EXECUTE = 4
BATCH = 24
SEED = 18371
UPDATES = 10000
CHECKPOINTS = (100, 500, 1000, 2000, 4000, 6000, 8000, 10000)
