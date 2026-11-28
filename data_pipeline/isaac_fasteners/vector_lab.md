# Articulated fastener grasp transfer

**Decision for 23:10 London.** All three independent development resets passed the native close, lift, 1.25 s hold and release probe. These probes contribute zero training windows. Use the separate native teacher admission manifest for learning. The probe ends with a release over the starting position, so the organiser placement score is zero in all three cases. [Native results](vector_lab_native-v1.json) · [Training decision](DECISION_2310.md)

| Flat target | Dev seed | Planned jaw offset | Native peak lift | Native minimum hold lift | Native relative slip during hold | Native peak pad normal |
|---|---:|---:|---:|---:|---:|---:|
| Shallow-chamfer M24 nut | 13717011 | 0 mm | 55.8 mm | 54.1 mm | 0.050 mm | 44.8 N |
| Deep-chamfer M24 nut | 13717012 | +1.5 mm | 55.7 mm | 54.0 mm | 0.042 mm | 45.0 N |
| Narrow-rim washer | 13717013 | −1 mm | 57.1 mm | 55.5 mm | 0.029 mm | 46.2 N |

Each native trial completed 1,080 recorded physics steps, with bilateral pad force above 0.001 N throughout all 250 hold steps and no protective stop. The native probe uses privileged geometry to align the jaws. It tests contact after acquisition. The RGB participant's ability to recognise a nut or seat it needs separate scored trials. Morphology, yaw and jaw offset vary together across the three resets. Each simulator pair receives the same frozen controls. The panel measures transfer on each case and cannot isolate a causal shape or yaw effect. Three unique development resets matched zero entries in the 306 frozen evaluation, training, and evidence files checked.

All three target meshes are local derivatives of public Project Sim catalog geometry. The arm, gripper and distant M36 decoy come from the organiser kit. Vikkash confirmed the physical competition kit is 3D-printed. Source catalog material names describe the downloaded assets only. No physical material or finish was measured here. The current organiser's M24 contact geometry uses a convex mesh hull, which closes the nut bore. The narrow washer uses sixteen contact boxes and retains its bore. The same collision representations and measured inertias are exported to PhysX. Arm and gripper links retain their compiled native collision shapes. The Lab scene isolates the grasp volume, omitting the fixture and distant decoy. Geometry is attributed to Project Sim by Kaedim, CC BY 4.0, catalog revision `827f45cdffe63ae699351fdba58c50de73e4d40a`. [Asset manifest and dimensions](vector_lab_native-v1.json)

## Isaac Lab protocol

Each of the three environments contains a fixed-base UR12e and Robotiq 2F-140 with six arm hinges, eight gripper hinges, two spherical loop closures and three mimic relations. Isaac Lab steps PhysX on the CPU in an NVIDIA L40S sandbox. The vectorised articulation receives joint-position targets at 5 ms, with the native UR gains and force caps. The native gripper split tendon is approximated by two synchronised half-torque drives. No body pose is set during the probe. Pad force is measured between the reported follower rigid body and the target in Lab, and at the individual pad box in MuJoCo. These definitions can differ if the follower mesh touches the target. [USD angular drive units](https://openusd.org/release/api/class_usd_physics_drive_a_p_i.html) · [PhysX mimic joint relation](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_mimic_joint_a_p_i.html)

The first sandbox, `sb-XK32yWI1I6kISiW1XmN71S` in app `ap-rwyKPyVGLxpUOCyZElO47c`, registered all three 14-DOF articulations. Its fixed-joint frames were invalid, displacing the pads before actuation. Its contact results are excluded. It used 28.00 L40S seconds, with estimated combined compute of $0.02776. The corrected exporter rejects unnormalised or nonfinite joint frames. The original device, per-joint motion and first-step pad errors are preserved. [Rejected run receipt](vector_lab_rejected-v1.json)

The first corrected Modal request, `ap-E7DbjSi5UzJ2cNaRji3Apv` / `sb-AsuRji4Kih9uIM1Ye0ljaE`, was still unallocated after 603.82 s and reported zero GPU seconds. The app was stopped before the L4 fallback was requested. The fallback used the same pack hash, 6 CPU cores, 32 GiB and CPU PhysX. Modal also reported no started task and zero GPU seconds for L4 app `ap-XW4ymuV3b64NSR6amdV92n` / sandbox `sb-HfeH9tzQWPePuXosMHY5Bh` at 488.64 s. Both requests were stopped. The corrected physics comparison remains blocked by allocation. The only actual Lab device for this experiment was the initial L40S. Total recorded sandbox usage across the three requests was 28.00 L40S seconds, 168.00 CPU-core seconds and 895.98 GiB-seconds. Estimated combined compute was $0.02776. [Provider receipts](vector_lab_provider-v1.json) · [Modal pricing](https://modal.com/pricing)

## Reproduction and scope

DATA-03, simulation/data lane, input commit `14a9bc0e1d552dc79e16c80a8580e5ff4b7f4672`. Inputs and raw traces are in `.local/isaac-fasteners/vector-lab-v1/`. `pack2/manifest.json` identifies the native trace and corrected USD. The seed bank is reserved for simulator comparison. Keep it out of policy training and scored holdout selection.

The private Modal volume `reality-check-flux3-pilot` holds the inputs and receipts at `/isaac-fasteners/20261128T2227/contact/articulated-lab-v1.tar.gz`. SHA-256 `fb58f533b0ab626079aa3997f32b64f7fe65600f50eba17be0c120c34f2af3eb`. The 23:21 London provider billing snapshot attributed approximately $0.95 across the documented perception, contact and articulated apps. Workspace billed cost was $0.

```sh
python -m data_pipeline.isaac_fasteners.vector_lab_prepare \
  --engine "$RC_ENGINE_DIR" --assets .local/projectsim-paired-pilot-v1/rebuilt-assets --out "$NEW_PACK"
python -m data_pipeline.isaac_fasteners.vector_lab_launch \
  --pack "$NEW_PACK" --out "$NEW_RUN" --cap-seconds 360
python -m data_pipeline.isaac_fasteners.contact_usage "$NEW_RUN/run.json"
python -m data_pipeline.isaac_fasteners.vector_lab_compare \
  --pack "$NEW_PACK" --run "$NEW_RUN" --out "$NEW_COMPARISON"
```
