"""Open a stage in a running Isaac Sim GUI and make it show what the offline render shows.

Run through Kit's --exec, at startup:

  $ISAAC_DIR/isaac-sim.streaming.sh --enable omni.rtx.spg \
      --/renderer/multiGpu/enabled=false --/isaac/startup/create_new_stage=false \
      --exec "tools/isaac/open_stage.py output/<scene>/5_isaac_usd/scene.usd"

A .usd path handed to isaac-sim.sh as a plain argument is IGNORED: the app starts on an
empty stage and nothing says so - the giveaway is the GPU sitting at a couple of GB with
a stage that should cost far more. --exec is the way in.

create_new_stage=false is needed too: isaacsim.app.setup creates an empty stage from an
async task that finishes after --exec has run, and silently replaces the one opened here.

The four settings are not a preference. The GUI turns on its own default light rig, which
the offline renderer does not have: cast shadows, ambient occlusion and indirect bounces
land on the mesh and show through the semi-transparent gaussians as grey clouds on the
floor. Judging an export before turning them off means blaming the export for the
viewport. What is left after this is the real defect.
"""
import sys

import carb.settings
import omni.usd

path = sys.argv[1] if len(sys.argv) > 1 else None
if path:
    omni.usd.get_context().open_stage(path)
    print(f">> open_stage: {path}")

s = carb.settings.get_settings()
s.set("/rtx/shadows/enabled", False)
s.set("/rtx/ambientOcclusion/enabled", False)
s.set("/rtx/indirectDiffuse/enabled", False)
s.set("/rtx/sceneDb/ambientLightIntensity", 1.0)
print(">> viewport: shadows, ambient occlusion and indirect diffuse off, ambient 1.0")
