# Frozen episode catalog

Open [the localhost catalog](http://127.0.0.1:8796/) on the team Mac. Select Training or Development, filter by task family, or search by seed. Open Rerun links to the recording for that reset. The first request for an uncached seed fetches its stored private shard and converts the episode locally. The recording cache is capped at 500 MiB.

The Current views and Goal views tabs show the three original JPEG streams. Current views advance only at real teacher decision boundaries. The gripper plot shows the measured opening before each command and the commanded absolute opening at every applied step. Both use the recorded step and the pack's 20 Hz control clock.

The server pins the physically frozen index `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. The 12 development episodes are separate from the 300 training episodes. Unlisted seed URLs return HTTP 404.

To restart on the team Mac, run these processes from the collection worktree. The Rerun SDK environment is `/private/tmp/rc-smolvla-pilot/venv` (0.26.2). The server needs the authenticated Modal CLI to read the private volume, or an existing volume mount supplied through `SCALE_VOLUME_MOUNT`.

```sh
root="$HOME/.t3/projects/reality-check-hack/.local/scale-public/v1"
/private/tmp/rc-smolvla-pilot/venv/bin/python -m data_pipeline.scale_public.viewer.server "$root"
```

```sh
/private/tmp/rc-smolvla-pilot/venv/bin/rerun --serve-web --bind 127.0.0.1 --web-viewer-port 8797 http://127.0.0.1:8796/recordings/23681000.rrd
```
