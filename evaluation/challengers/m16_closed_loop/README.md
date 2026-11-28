# DEX-13 M16 insertion

On public development seed 3, camera registration put the 20 mm bore within 1 mm of its true centre. The held M16 moved inside the fingers during the leaning-bolt regrasp. The champion continued to aim a fixed point 133 mm along the palm approach axis. By the start of insertion, the actual tip was outside the bore. The part finished released and at rest beside the intended seat.

The candidate measures the threaded shank silhouette against the coloured fixture during the existing wrist turn. The jaw opening, known shank radius and wrist-camera geometry give a palm-frame tip estimate. Two observations must agree within 4 mm. A clear cap, two visible edges and an unusually shallow or deep estimate are required. The correction changes the held-tip vector used by the existing insertion waypoints. It adds no motion or observation calls. The ordinary grasp, regrasp clearance and nut and tray controllers remain the champion's.

## Development evidence

| Native development seed 3, office | Champion | Final wrist correction |
|---|---:|---:|
| Mac lateral tip error at start of insertion | 23.5 mm | 0.9 mm |
| Mac terminal M16 distance to seat reference | 58.20 mm | 1.02 mm |
| Mac M16 and nut completed | No | Yes, step 1,140 |
| Mac engine score | 8.83 | 72.73 |
| Mac robot contact with M24 decoy | 17 sampled steps | 17 sampled steps |
| Mac largest M24 displacement | 41.64 mm | 41.64 mm |
| Mac peak TCP force | 62.42 N | 43.49 N |

The M16 was clamped at about 111 mm on the Mac. The native Linux development run produced a deeper grasp, around 153 mm. On Linux the two-sided estimate reduced the tip's initial lateral miss from 20.3 mm to 1.0 mm and the M16 seated at step 952. The subsequent nut skill reached the episode horizon. Same-seed results are compared within each runtime. Seed 3 informed the correction.

## First freeze

The shallow-only freeze completed 37/40 fresh conditions, exactly matching the champion's actions. Of 36 fresh fixture conditions, 35 reached insertion and 34 presented the M16 in the expected grasp envelope. All 34 seated. Across 16 fresh authored layouts, switching the requested order preserved the initial physics and all six photographs. Both policies completed 30/32 orders, 4/4 ordinary public fixture and 3/4 public tray conditions. All eleven additional controls had identical actions, including the M36 variant and both tray targets.

A separate 24-family panel forced a native leaning M16 at reset. Both policies completed 13/24; 18 reached the insertion stage, and 13 presented the requested tip in the grasp envelope. Both had identical action sequences throughout. Two runs touched a previously seated nut while handling the bolt. Neither lost that placement. The maximum motion of a non-goal part was 462.12 mm in both arms. The held-tip correction cannot recover a bolt that the robot fails to bring to insertion.

[First freeze evidence](evidence/fresh-summary.json) · [Leaning evidence](evidence/leaning-summary.json) · [Mac development pair](evidence/mac-development-3.json)
