"""Extract the biomechanical variables of the 30 simulation sets from the OpenSim outputs in opensim/results/
and compare them with data/raw/bio_30sets_v4_opensim.csv.
  - sum moment l / r : sum over frames and joints of |joint moment| (14 DOF per side, N m), from inverse dynamics
  - mean power l / r : time mean of sum(moment x angular velocity) per side (W); angles low-pass filtered at 6 Hz
  - Com x / y / z    : time mean of the whole-body centre of mass (m), from Body Kinematics
Hand masses (Table 3.7): left 1.4575 / 0.9575 / 0.4575 kg (configurations A / B / C);
right m_R = (17.1155 + m_L) / q - 17.1155, where 17.1155 kg is the fixed limb mass on each side."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
ARM = ("arm_flex", "arm_add", "arm_rot", "elbow_flex", "pro_sup", "wrist_flex", "wrist_dev")

def sto(f):
    lines = open(f).readlines(); k = [i for i, l in enumerate(lines) if l.strip() == "endheader"][0]
    return pd.read_csv(f, sep=r"\s+", skiprows=k + 1)

def extract():
    kin = sto(HERE / "motion" / "spinno13_IK_widepelvis_noNeck.mot"); t = kin.time.values
    fs = 1 / np.median(np.diff(t)); b, a = butter(4, 6 / (fs / 2))
    K = pd.DataFrame(filtfilt(b, a, kin.drop(columns="time").values, axis=0), columns=kin.columns[1:]); K.insert(0, "time", t)
    rows = []
    for k in range(1, 31):
        q = round(((k - 1) // 3 + 1) / 10, 1); mL = [1.4575, 0.9575, 0.4575][(k - 1) % 3]; mR = (17.1155 + mL) / q - 17.1155
        ID = sto(HERE / "results" / f"set{k}_id.sto")
        kk = K.set_index("time").reindex(ID.time, method="nearest", tolerance=1e-4)
        om = pd.DataFrame(np.gradient(np.radians(kk.values), ID.time.values, axis=0), columns=kk.columns, index=ID.index)
        o = {"set": f"set{k}"}
        for s in "lr":
            cols = [c for c in ID.columns if c.endswith(f"_{s}_moment") and "beta" not in c]; arm = [c for c in cols if c.startswith(ARM)]
            o[f"sum moment {s}"] = ID[cols].abs().values.sum(); o[f"sum moment arm {s}"] = ID[arm].abs().values.sum()
            o[f"mean power {s}"] = sum(ID[c] * om[c[:-7]] for c in cols if c[:-7] in om).mean()
        o["sum moment l / sum moment r"] = o["sum moment l"] / o["sum moment r"]
        P = sto(HERE / "results" / f"set{k}_BodyKinematics_pos_global.sto")
        for ax in "XYZ": o[f"Com {ax.lower()}"] = P[f"center_of_mass_{ax}"].mean()
        o["ratio"] = q; o["m_hand_l"] = mL; o["m_hand_r"] = round(mR, 4); rows.append(o)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    B = extract(); ref = pd.read_csv(HERE.parent / "data" / "raw" / "bio_30sets_v4_opensim.csv")
    cols = [c for c in ref.columns if c != "set"]
    diff = float((B[cols].values - ref[cols].values).__abs__().max())
    B[ref.columns].to_csv(HERE / "bio_30sets_extracted.csv", index=False)
    print(f"extracted 30 sets; max difference from data/raw/bio_30sets_v4_opensim.csv = {diff:.2e}")
    print("OPENSIM EXTRACTION MATCHES" if diff < 1e-9 else "OPENSIM EXTRACTION DIFFERS")
