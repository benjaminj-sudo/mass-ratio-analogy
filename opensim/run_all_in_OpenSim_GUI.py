# Re-run Inverse Dynamics and Body Kinematics for the 30 simulation sets in the OpenSim 4.5 GUI.
# 1. Set ROOT below to the full path of this 'opensim' folder on your computer.
# 2. In OpenSim: Window > Scripting Shell, then type
#        exec(open('/full/path/to/opensim/run_all_in_OpenSim_GUI.py').read())
# Results (setN_id.sto, setN_BodyKinematics_*.sto) are written to opensim/results/.
import org.opensim.modeling as osim

ROOT = '/full/path/to/mass-ratio-analogy/opensim/'   # <-- edit this line

for k in range(1, 31):
    idt = osim.InverseDynamicsTool(ROOT + 'setups/set%d_ID_setup.xml' % k)
    idt.setModelFileName(ROOT + 'models/set%d.osim' % k)
    idt.setCoordinatesFileName(ROOT + 'motion/spinno13_IK_widepelvis_noNeck.mot')
    idt.setResultsDir(ROOT + 'results')
    idt.run()
    bk = osim.AnalyzeTool(ROOT + 'setups/set%d_BK_setup.xml' % k)
    bk.setModelFilename(ROOT + 'models/set%d.osim' % k)
    bk.setCoordinatesFileName(ROOT + 'motion/spinno13_IK_widepelvis_noNeck.mot')
    bk.setResultsDir(ROOT + 'results')
    bk.run()
    print('finished set%d' % k)
print('ALL DONE')
