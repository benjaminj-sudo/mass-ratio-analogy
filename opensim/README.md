# OpenSim simulations (30 sets)

Inputs and outputs of the 30 musculoskeletal simulations used in the study (OpenSim 4.5 GUI; re-checked with OpenSim 4.6).

```
models/    set1.osim ... set30.osim   Rajagopal et al. (2016) full-body model, segment lengths scaled to the
                                       participant (OpenCap), segment masses per thesis Table 3.5, hand masses per Table 3.7
setups/    setN_ID_setup.xml           Inverse Dynamics: 3.9-5.5 s, 6 Hz low-pass, muscles excluded, no ground reaction forces
           setN_BK_setup.xml           Body Kinematics (whole-body centre of mass)
motion/    spinno13_IK_widepelvis_noNeck.mot
                                       joint angles from inverse kinematics of the OpenCap trial (LaiUhlrich2022 model,
                                       pelvis_rotation range widened to +/-720 deg, Neck marker excluded, 49 markers)
results/   setN_id.sto                 joint moments (inverse dynamics output)
           setN_BodyKinematics_pos_global.sto   centre-of-mass position (Body Kinematics output)
run_all_in_OpenSim_GUI.py              re-runs all 30 sets in the OpenSim GUI (Window > Scripting Shell)
extract_variables.py                   computes the biomechanical variables from results/ and checks them
                                       against ../data/raw/bio_30sets_v4_opensim.csv
```

Set k uses mass ratio q = ceil(k/3)/10 and configuration A, B, C for k mod 3 = 1, 2, 0
(left hand 1.4575 / 0.9575 / 0.4575 kg; right hand m_R = (17.1155 + m_L)/q - 17.1155 kg).

**Re-running the simulations:** edit `ROOT` in `run_all_in_OpenSim_GUI.py`, then in OpenSim choose
*Window > Scripting Shell* and run `exec(open('<ROOT>run_all_in_OpenSim_GUI.py').read())`.
Warnings about missing `.vtp` geometry files only affect the 3-D display, not the results.

**Checking the extracted variables (no OpenSim needed):** `python opensim/extract_variables.py`
(also run automatically by `run_all.py`).

The raw video recordings are not included to protect the participant's privacy.
