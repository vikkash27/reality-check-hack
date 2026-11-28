# First failed manipulation phase at 300 parents

Each replay used the frozen active FLUX patch hybrid and enforced safety. For every seed the six reset JPEGs, initial physics state, complete applied joint-increment and gripper stream, terminal state, score and step count matched the original benchmark. The traces record left and right finger-pad contacts and the scorer's geometric pose, release and rest flags after every applied row. Lift is the change in the target body origin's height from reset. A contact-supported lift requires a pad touching the target during the rise. Each episode ran to its 1,200-step limit and scored zero.

| Public reset | First failed phase | Physical evidence |
|---|---|---|
| 25161000, bolt to tray | Approach to the bolt | The executor retried at step 157 and declared the target missing at 313. The first pad contact came at 468, after both approach attempts. All 181 pad-contact rows were unilateral. Maximum rise was 0.416 mm. |
| 25161001, washer to tray | Approach to the washer | Retry began at 121 and the target was declared missing at 241. Neither pad touched the washer on any sampled step. The maximum rise was below 0.001 mm. |
| 25161016, bolt-first fixture | Smaller-bolt approach | The executor entered its bolt failure state at 151. The later nut observation also failed. No pad contacted either target. Maximum smaller-bolt rise was 0.060 mm. |
| 25161017, nut-first fixture | Nut observation before grasp | The nut skill failed from its observation stage at 113. The smaller-bolt approach subsequently failed at 271. Neither target touched a finger pad. Maximum nut rise was below 0.001 mm. |

All four lacked a target lift of 10 mm with pad contact. The engine recorded no geometrically seated target and no release in the goal pose. Its terminal released flag alone means the robot was clear of the target. The compressed per-step records preserve the evidence for these distinctions.
