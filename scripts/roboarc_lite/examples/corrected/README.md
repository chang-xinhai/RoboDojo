# Corrected trajectories for RoboARC-Lite

Each episode starts at the released seed-zero home state and runs until the original task grader reports success. The upper film panel shows released RoboARC. The blanket uses its published VBD cloth solver coupled to MuJoCo. The lower panel shows RoboDojo (Isaac Sim). Both consume the same saved action archive. Their graders stop independently. The videos align available frames by physical time and retain the later engine's ending.

| Task | Who chose the correction | Official prefix | Native success row | Isaac success row | Evidence |
| --- | --- | ---: | ---: | ---: | --- |
| Bed Bolt 03 | GPT-6.2 Astra Extra High | 15,151 | 15,220 | 16,185 | [Movie](bed-bolt-03.mp4) · [Controls](bed-bolt-03.npz) · [Grade and runtime](bed-bolt-03.json) |
| Bed Bolt 05 | GPT-6.2 Astra Extra High | 1,220 | Exhausted at 42,541 (grade 0) | 42,541 | [Controls](bed-bolt-05.npz) · [Grade and runtime](bed-bolt-05.json) · [Dual-engine recording](bed-bolt-05.mp4) · [Contacts and action provenance](bed-bolt-05-physics.json) |
| Blanket Fold 04 | Scripted material-point corrections | 5,680 | Exhausted at 9,064 (grade 0) | 8,907 | [Controls](blanket-fold-04.npz) · [Grade and runtime](blanket-fold-04.json) · [Dual-engine recording](blanket-fold-04.mp4) · [Physical measurements](blanket-fold-04-physics.json) |
| Cast Keyhole 03 | GPT-6.2 Astra Extra High | 12,202 | 12,202 | 12,421 | [Movie](cast-keyhole-03.mp4) · [Controls](cast-keyhole-03.npz) · [Grade and runtime](cast-keyhole-03.json) |
| Cast Keyhole 05 | Scripted right-gripper release | 14,587 | 14,587 | 14,741 | [Movie](cast-keyhole-05.mp4) · [Controls](cast-keyhole-05.npz) · [Grade and runtime](cast-keyhole-05.json) |
| Fiber Bundling 09 | Scripted ring and sheath alignment from measured fiber geometry | 8,604 | Exhausted at 14,756 (grade 0) | 14,756 | [Dual-engine recording](fiber-bundling-09.mp4) · [Controls](fiber-bundling-09.npz) · [Grader, action ledger and runtime](fiber-bundling-09.json) |
| Fiber Bundling 09 (frozen input) | Scripted ring and sheath alignment | 8,604 | 14,719 | 14,717 | [Dual-engine recording](fiber-bundling-09-frozen.mp4) · [Controls](fiber-bundling-09-frozen.npz) · [Original graders and physics](fiber-bundling-09-frozen.json) |
| Hedgehog in Cage 07 | Scripted hold | 7,224 | 7,224 | 7,242 | [Movie](hedgehog-in-cage-07.mp4) · [Controls](hedgehog-in-cage-07.npz) · [Grade and runtime](hedgehog-in-cage-07.json) |
| IKEA 365+ | GPT-6.2 Astra Extra High | 34,400 | Exhausted at 163,289 (grade 0) | 163,289 + 400 held controls | [Dual-engine recording](ikea-ikea365.mp4) · [Controls](ikea-ikea365.npz) · [Original endpoint and support checks](ikea-ikea365.json) |
| IKEA 365+ (shorter episode) | GPT-6.2 Astra Extra High | 34,400 | Exhausted at 140,405 (grade 0) | 140,405 + 400 held controls | [Dual-engine recording](ikea-ikea365-140405.mp4) · [Controls](ikea-ikea365-140405.npz) · [Both grades and support loads](ikea-ikea365-140405.json) |
| Knot Untying 05 | Scripted wrist correction | 2,040 | 2,391 | 2,596 | [Movie](knot-untying-05.mp4) · [Controls](knot-untying-05.npz) · [Grade and runtime](knot-untying-05.json) |

Bed Bolt 03 paused during tool withdrawal, above the bolt and above the support. The tool settled after release with 83.869 mm insertion and 14.714 turns. A separate home run also passed by replaying all 15,540 released controls and then holding the final command for 396 rows. Hedgehog 07 needed 18 additional rows of the final control to complete its 2.000-second dwell. [Settling traces](settling.png) · [Single-hold controls](bed-bolt-03-final-hold.npz) · [Single-hold grading receipt](bed-bolt-03-final-hold.json)

In Bed Bolt 05 the controller used the measured slot position to guide the tool, placed the long arm of the hex key across two existing bed-frame supports, and withdrew. At the first passing control the bolt depth was 83.775 mm after 14.698 turns, and the assembly had remained quiet for 0.500 s. Two fresh public Isaac runs, one with four RGB cameras and one without cameras, matched at all 42,542 state boundaries. In the last 200 physics ticks, the two supports carried median resultant forces of 0.614 and 0.596 N. Both robot hands had released the tool and bolt throughout. The video compares the two engines at 710 matched instants. The released simulator repeated the same controls twice with grade 0. It measured 47.661 mm insertion and 1.431 turns. Isaac recorded eight earlier forcing events. The largest measured 436.3 N at a right finger against the bed frame. [Measured force and quiet-time traces](bed-bolt-05-release.png) · [Force history and original grade](bed-bolt-05-physics.json)

Cast Keyhole 03 opened the right gripper after the full released reference. The target passed 219 controls later with a continuous 0.500-second dwell. Knot Untying 05 held the released right wrist at its row-2,040 target and continued the left arm's original actions. At success the robot-to-rope clearance lower bound was 12.784 mm and peak rope speed was 0.515 mm/s.

Cast Keyhole 05 held the final command for 80 controls, ramped the right gripper from 2 to 37 mm over 16 controls and held it open for 58 more. The right hand released the silver piece on control 14,669. A physical positive control produced a deep-contact review with the same measuring code. The package includes the contact SDK and source, measured solver witnesses, raw-force moment audit and a reproduction command. [Comparison and physical positive control](cast-keyhole-05-contacts.json) · [Cast Keyhole 05 replay package](cast-keyhole-05-replay.tar.gz)

The Blanket Fold 04 discovery on an RTX 5090, the repeat on an RTX PRO 6000 and a fresh RTX 5090 run via the public replay-example command produced identical state logs at all 8,908 boundaries including reset. The default configuration at `ddde39d` exhausted the same 9,064 controls at grade 0. The current ordinary replay command loads the fingertip contact parameters and finite slider motors at reset. It passed on both hosts at control 8,907, and all 8,908 state boundaries matched the discovery byte for byte. [Ordinary replay receipts](blanket-fold-04-default.json) The left hand regrasped nine material nodes near the far-left corner and released them at control 8,811. At terminal confirmation the original grader measured a 30.0 mm stack, fitted outline IoU of 0.954 and a 16.36 mm conservative robot clearance. The recorded material setup preserves the two friction coefficients on all measured collision leaves. The SDK readback records the friction-memory flag changed on the twelve opposed fingertip leaves at reset. [Final grasp and settling trace](blanket-fold-04-landing.png) · [Original grade and SDK readback](blanket-fold-04-physics.json) · [SDK libraries and C++ sources](blanket-fold-04-materials.zip)

Four synchronized depth streams contain 687 frames per camera. The supplemental pass reproduced all 8,908 state boundaries of the RGB run byte for byte. It recorded all 2,091 cloth nodes, cloth reaction forces and moments on the six gripper links, and the PhysX point and friction-anchor impulses. The archived sensor channels are mechanical. [Synchronized RGB, depth, cloth nodes and force history](blanket-fold-04-sensors.png) · [Per-file inventory and measurements](blanket-fold-04-modalities.json)

In Fiber Bundling 09, compare the center of each strand and the projected axis of the front sheath with the ring aperture before advancing. A 6 mm change in the early approach preserved the later bend margin. The controller adjusted the tool pose, eased the feed under load and then held it steady. The released grader confirmed 16 of 16 strands, a maximum bend of 22.396°, a red-strand lay error of 2.10° and 0.500 s of stability. All 14,756 submitted controls match the actuator input at the public float32 boundary. [Original grade and controller provenance](fiber-bundling-09-physics.json) · [Measured passage and bend](fiber-bundling-09-passage.png)

In IKEA 365+ the live controller completed all seven operations, withdrew both grippers and held the final command. The original checks measured peak angular speeds of 0.03748 and 0.04458 rad/s at the submission endpoint and one second later. The bowl remained supported under gravity and under the extra 2 N test load at both times. The frozen archive includes 400 repeated commands that an earlier live check recorded as a hold. The raw receipt retains both the submitted-row counter and the physical tick number. The released simulator received the same file twice. It passed release and rest checks and scored 0 on the assembly goal. [Seven operations and terminal loads](ikea-ikea365-checks.png) · [Physical and native receipts](ikea-ikea365-physics.json)

## Replay

Use the public entry point below for any example in the table. It loads the published controls, the recorded Isaac controller and the contact libraries used by that case. It verifies the submitted controls and source checksums and reads the original terminal grade. Set `ISAAC_PYTHON` to the interpreter in the Isaac Sim 6.2 environment. These recordings contain camera RGB and mechanical state. Each receipt lists the captured cameras and frame counts. [Environment setup](../../../README.md#roboarc-lite-official-reference-replays)

```bash
task=knot-untying-05
bash scripts/robodojo.sh roboarc-lite prepare --task "$task" \
  --roboarc "$ROBOARC_ROOT" --out "$RUNS/instances"
bash scripts/robodojo.sh roboarc-lite replay-example --task "$task" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" \
  --out "$RUNS/isaac-$task-corrected" --gpu 0
```

Use `--task fiber-bundling-09 --variant frozen` to reproduce the 14,885-row submission. This is the example that passes both engines. The released simulator passed twice at row 14,719. Its telemetry recorded four forcing events and zero review events. Isaac passed at row 14,717 with a maximum strand bend of 22.394°. The film covers 701 matched instants and preserves the two distinct terminal frames.

The default Fiber Bundling 09 replay captures 704 images per camera. Isaac passed on the last submitted row. On the same controls all native geometric checks passed, including the 11.366° maximum bend. The native stability clock reached 0.4775 s, nine physics ticks short of its 0.500 s threshold. The default film retains 703 matching instants and the two terminal observations. L40 and RTX PRO 6000 each reproduced all 22 physical-state fields and the original grade. Their 269,326,298-byte HDF5 files have identical SHA-256 digests. [Cross-host field comparison](fiber-bundling-09-cross-host.json) [Default input and both terminal grades](fiber-bundling-09.json)

On the default IKEA 365+ episode, both public Isaac runs produced identical positions, velocities and applied controls at all 163,690 boundaries. The native verifier completed two of seven operations in two fresh runs. The dual-engine film covers 749 matching instants from reset through 409.2225 s. [Main recording](ikea-ikea365.mp4)

Use `--task ikea-ikea365 --variant 140405` in the replay example command for the shorter IKEA 365+ episode. Its two independent Isaac runs produced identical complete position, velocity and applied-control histories. The released simulator accepted the first two assembly operations. Isaac accepted all seven at the end of the actions and after the one-second hold. The film covers all 750 instants from reset through the hold.

To run the same Blanket Fold 04 controls with the branch's default physics, use the prepared instances from the setup step.

```bash
ROBOARC_KIT_THREADS=4 bash scripts/robodojo.sh roboarc-lite replay \
  --task blanket-fold-04 --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" \
  --trajectory scripts/roboarc_lite/examples/corrected/blanket-fold-04.npz \
  --out "$RUNS/blanket-fold-04-default" --no-video
```

Use `--no-video` for a physics-only repeat. The ordinary `roboarc-lite replay` command uses the branch's current physics configuration. The corrected controls for Cast Keyhole 03, Hedgehog 07 and Knot 05 scored 0 with the default configuration at `ddde39d` on RTX PRO 6000. All three scored 1 in the configurations identified in the table. [Default-physics comparison](default-physics-comparison.json)

Four recorded configurations passed the public entry point on a Ryzen 9 9950X / RTX 5090 host. Bed Bolt 03 completed 16,185 controls, Cast Keyhole 03 completed 12,421, Cast Keyhole 05 completed 14,741 and Knot Untying 05 completed 2,596. Hedgehog 07 completed all 7,242 controls on that host with grade 0. Its state history first differs from the successful Xeon Platinum 8374C / L40 recording at control 491. The eight loaded PhysX/Kit library checksums checked on the two hosts match. The public entry point on the L40 host repeated the recorded grades and control counts for Hedgehog 07, Cast Keyhole 03, Cast Keyhole 05 and Knot 05. For Cast Keyhole 05, both hosts matched the film at all 14,742 measured boundaries, including reset. The comparison covers the physics clock, joint positions, velocities and efforts, active grasp welds and rigid-body poses and velocities. All 7,243 observed states of the L40 Hedgehog run, including reset, matched the recording. The CPU, GPU and driver differ across these hosts. [Per-episode receipts and loaded physics libraries](hardware-verification.json)

On Linux hosts where the Keyhole 03 SDK reports a missing `GLIBCXX_3.4.32`, supply a compatible C++ runtime via `--libstdcxx /path/to/libstdc++.so.6`.

From the RoboDojo repository root, the following reproduces the native grade on the saved Knot 05 controls. Set `RUNS` and `ROBOARC_ROOT` as in the environment setup.

```bash
task=knot-untying-05
bash scripts/robodojo.sh roboarc-lite native --task "$task" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" \
  --trajectory "scripts/roboarc_lite/examples/corrected/$task.npz" \
  --out "$RUNS/native-knot05-corrected"
```

Recover the archived target source and input after installing Isaac Sim 6.2 and preparing the released instance. For a task with a separate replay package below, use its launcher and SDK.

```bash
python scripts/roboarc_lite/examples/recorded-runtimes.pyz knot-untying-05 corrected /tmp/roboarc-knot05
```

Cast Keyhole 03 ships the recorded contact SDK, source, submitted controls, both grades and a checksum verifier. [Cast Keyhole 03 replay package](cast-keyhole-03-replay.tar.gz)

The Knot 05 package includes the exact controller, source and smoke-test manifest. Its launcher accepts a prepared scene and the recorded MuJoCo 3.14.0 compiler. The Hedgehog 07 package also carries the two SDK material libraries and their sources. Both packages were unpacked in a clean directory and exercised in Isaac. [Knot 05 replay package](knot-untying-05-replay.zip) · [Hedgehog 07 replay package](hedgehog-in-cage-07-replay.tar.gz)

To inspect exactly which control channels changed, rebuild the action matrix from the released reference and compare every row to the published NPZ. The optional output uses minimal archive metadata. The graded files in the table preserve the exact submitted archive bytes. [Correction code](reference_corrections.py)

```bash
python scripts/roboarc_lite/examples/corrected/reference_corrections.py knot-untying-05 --roboarc "$ROBOARC_ROOT"
```
