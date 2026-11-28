# Project Sim development assets

Run these commands from the repo root. The CLI uses the Python standard library.

```sh
python tools/projectsim_assets.py preview
python tools/projectsim_assets.py preview-measured --photo-upload-id upl_photo --capture-upload-id upl_capture
python tools/projectsim_assets.py job JOB_ID
python tools/projectsim_assets.py download ASSET_ID /scratch/projectsim/ASSET_ID
```

The preview commands print the method, URL, headers, body and credit note locally. The CLI only sends GET requests. The job and download commands read an authorised bearer token from `PROJECTSIM_TOKEN`. Use `--api-base` only with synthetic loopback fixtures. Inspect `resource` for the resource type and ID. If `retried_by` is present, inspect that job next. A variation set ID identifies the set. Use a completed member's asset ID for download. A create replay with the same `Idempotency-Key` and body returns the original response. Use a new key for an intentionally separate order. [Authentication](https://docs.projectsim.ai/getting-started/authentication) · [Jobs and assets](https://docs.projectsim.ai/guides/jobs-and-assets) · [Variation Sets API](https://docs.projectsim.ai/api-reference/variation-sets)

## Four-credit pilot

The fixed procedural preview describes a team-specific 80 × 40 × 25 mm rigid block for comparing parallel-jaw grasps across matte nylon, rough rubber and brushed aluminium. Those dimensions and materials are prompt targets. Measure the output, weigh it and validate contact/friction in the intended simulator before using it as calibration evidence. Procedural generation costs one credit per member and requires at least ten members. Keep this preview on file for a larger budget. [Procedural variation sets](https://docs.projectsim.ai/creating-assets/procedural-variation-set) · [Authentication and credits](https://docs.projectsim.ai/getting-started/authentication)

The measured preview describes the required inputs for reconstructing one physical copy of the block at real-world scale. Replace the illustrative IDs with the IDs of one subject photo (PNG, JPEG or WebP) and one continuous MP4 or MOV orbit of the same block beside a verified, full-scale ChArUco print. The board supplies metric scale. Take caliper readings on the real block for comparison. The documented reservation is **six credits**, with a **four-credit** settlement for reconstruction. A successful measured reconstruction would use four gift credits. The account must have six available for the temporary reservation. Use the existing fastener assets for the current appearance experiment; generation becomes useful if a specific missing object and a calibrated capture justify it. [Measured assets](https://docs.projectsim.ai/creating-assets/assets-measured) · [Capture instructions](https://docs.projectsim.ai/creating-assets/assets-measured/measured-capture) · [Reservation rules](https://docs.projectsim.ai/creating-assets/assets-standard#pricing)

## Packages and simulation checks

The downloader reads `GET /v1/assets/{asset_id}` for fresh signed URLs and downloads all file entries, keeping their relative paths so references resolve. It stages files in a sibling directory and publishes the package by rename after all transfers succeed. Use a new destination per asset. The provenance JSON captures asset and job IDs, file kinds, byte counts and locally computed SHA-256 digests. These hashes support later integrity checks. Signed storage receives no API token, and storage errors report the HTTP status without dumping the response body. If a URL expires, rerun the download to fetch fresh links. [Assets API](https://docs.projectsim.ai/api-reference/assets)

Procedural assets ship rigid-body USD, with articulation when requested. For standard or measured assets, `params.physics.simulator` selects the native export, including USD for Isaac Sim, MJCF for MuJoCo and URDF for SAPIEN. The asset schema also lists OBJ among possible deliverable kinds. Treat OBJ as geometry and retain the native physics package with its colliders, joints and referenced files. A convex hull suits a solid block. For an open container, a single hull can fill its cavity. Check decomposition or per-part collision shapes against the hand and lid sweep. [Parameters](https://docs.projectsim.ai/creating-assets/parameters) · [Assets API](https://docs.projectsim.ai/api-reference/assets)

For an opening lid, procedural prompts can describe a hinge, starting pose, and approximate travel. Inspect the exported hinge axis and limits, collider clearance, mass, and contact behaviour before rollout. The measured route currently has no articulation. [Procedural variation sets](https://docs.projectsim.ai/creating-assets/procedural-variation-set) · [Measured assets](https://docs.projectsim.ai/creating-assets/assets-measured)

## Verification

```sh
uv run --python 3.12 python -m unittest discover -s tests -p test_projectsim_assets.py
```

The HTTP fixtures use the published JobResponse and AssetDetail shapes. They cover local previews, authenticated job and asset reads, a full multi-file package, anonymous storage reads, checksum provenance and cleanup on failures. A separate token-free fetch retrieved the 977-byte CC BY 4.0 M10 bolt USDA master at revision `827f45cdffe63ae699351fdba58c50de73e4d40a` with SHA-256 `e38e8bcf2465782fb8310d9e0530a12cfc6eaa23f168e4cff018c78856ee7893`. The master is a USDA layer and may reference other catalogue files. Use the catalogue package for import. [Pinned bolt layer](https://huggingface.co/datasets/projectsim/simready-hardware/blob/827f45cdffe63ae699351fdba58c50de73e4d40a/masters/bolt_iso4017_m10x1p5_l30.usda) · [Catalogue](https://huggingface.co/datasets/projectsim/simready-hardware)
