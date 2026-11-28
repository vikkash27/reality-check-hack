# Bolt grasp recheck

The submitted VisionIK controller accepts a lift when measured gripper opening exceeds 0.04. In the captured missed-grasp trials, opening later settled near 0.073 during transfer. Successful reference grasps measured about 0.255. This challenger checks the live transfer observation against 0.10 and invokes the existing bounded retry once. The deployed controller observes only the instruction, current/goal cameras and proprioception.

The paired 420-step diagnostic used one development seed and four new seeds with both clean and deliberately disturbed trajectories. Clean results matched exactly. The recheck recovered the development miss and one of the four new disturbed cases. One new clean success still failed under disturbance. This is a diagnostic result on one part and one fault model. The candidate has no official submission. [Paired cases](evidence.json)
