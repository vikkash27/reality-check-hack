#!/bin/sh
# Exercise the exact staged code and weights with the published ARM64 runtime.
set -eu
bundle=$(cd "$1" && pwd)
pack=$(cd "$2" && pwd)
test "$(cat "$pack/PUBLISHED_FROM")" = 60b22acaa2deda6b93b18d8af04e178f62a7c561
image=ghcr.io/lucasucal/rc-policy@sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375
docker run --rm --network none --platform linux/arm64 --read-only \
  --tmpfs /scratch:rw,exec,mode=1777,size=2g -e TMPDIR=/scratch -e HOME=/scratch \
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=1 -e RC_WEIGHTS_DIR=/weights \
  -v "$bundle/source:/submission:ro" -v "$bundle/weights:/weights:ro" \
  -v "$pack/starter:/pack:ro" --entrypoint /bin/sh "$image" -ec '
    /opt/venv/bin/python -I -m rc_runtime --selfcheck --submission /submission
    mkdir /scratch/test
    cp -R /submission/. /scratch/test/
    cp -R /pack/scripts /pack/examples /scratch/test/
    exec /opt/venv/bin/python /scratch/test/scripts/selftest.py --weights /weights
  '
