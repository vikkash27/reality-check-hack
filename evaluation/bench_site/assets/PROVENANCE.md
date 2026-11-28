# Asset sources

The six camera images are decoded without retouching from the public engine's GET /tasks response on 28 November 2026. The engine used participant pack f864e36a1fd1d948222db176a43043a7e3b8db03. File prefixes 0 and 1 identify bolt_to_tray and bolt_and_nut_to_fixture. The suffix names the camera. They depict nominal goal scenes and do not represent a measured policy rollout.

IBM Plex Sans regular and semibold were downloaded from fonts.gstatic.com through the Google Fonts stylesheet on 28 November 2026. The family is supplied under the SIL Open Font License in OFL.txt. All assets are served locally.

The public simulation fasteners and three room packages derive from SimReady Hardware by Project Sim (Kaedim), CC BY 4.0, revision 827f45cdffe63ae699351fdba58c50de73e4d40a. The Reality Check competition converted them for MuJoCo. Its fixture is original. Source https://huggingface.co/datasets/projectsim/simready-hardware and licence https://creativecommons.org/licenses/by/4.0/ . An accessible credit page is linked from the console footer.

The six wrist JPEGs under `washer-pair/` come directly from native simulator policy observations on seeds 10005 and 10009 at steps 66, 126 and 288. Both episodes executed the recorded Neon washer plan and used the same camera-guided controller. [Rollout provenance](../../challengers/hybrid/evidence/neon.json)
