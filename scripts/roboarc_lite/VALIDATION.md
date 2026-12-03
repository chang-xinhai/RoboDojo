# RoboARC-Lite reference validation

## Follow-up validation

Across the 30 seed-zero tasks, 21 have a successful Isaac trajectory. Eleven passed official replay, five more passed an independent Astra episode, two passed with Astra corrections to the reference and three with scripted corrections to the reference. Each task contributes once. [Corrected trajectories and dual-engine recordings](examples/corrected/README.md) The original RoboARC verifier passed all 30 official references. The historical baseline below gives the results of the first comparison. [Recordings and frozen runtime index](examples/reference/README.md)

Cast Keyhole 05 passed from home after 14,741 controls on the recorded L40 configuration. Both arms replayed the full 14,587-row release. The right gripper then opened while the left retained the gold piece. The silver piece reached the receiving side, all required connections remained intact and the original grader confirmed 0.500 seconds of continuous stability. All 14,588 shared control boundaries, including reset, matched the preceding physics run on the recorded physical fields. The receiving adapter uses the unique solver witness for a certified contact pair, and retains ambiguous reports. A separate positive-control run triggered the original deep-contact review at 7.576 mm. [Grades, cameras and controls](examples/corrected/cast-keyhole-05.json) · [Replay package with contact observations and controls](examples/corrected/cast-keyhole-05-replay.tar.gz)

Rope Threading 06 and 07 each passed under independent Astra control. We also replayed their released standard actions in both engines. RoboARC passed both. On Isaac, 06 lost the second gate crossing by control 3,016 and 07 never registered the final gate crossing in 683 sampled states. The complete recordings use 5,230 and 4,091 official controls respectively. [Rope 06 standard replay](examples/diagnostics/rope-threading-06/README.md) · [Rope 07 standard replay](examples/diagnostics/rope-threading-07/README.md)

Wire Splicing 01 now applies the released wire contact impedance to its 160 plastic segments. A 1,500-control official replay grasped wire A with the left hand at 125 and the right hand at 724 and formed the eye at 853, matching the native event times. The eye opened again at 1,350. The full 14,882-row public replay scored 0 on Isaac and 1 on RoboARC. Both panels identify their official input and final score. [Complete four-camera replay](examples/diagnostics/wire-splicing-01/official-reference.mp4) A same-object reset restored the loaded materials and reproduced all 124 controls of the reset test. [Paired physical measurements and original predicates](examples/diagnostics/wire-splicing-01/README.md)

Restoring a sensor grasp from the released weld data now recovers the hand-frame drive axes used during normal acquisition. In a Fiber Bundling 09 test the restored joint matched the six SDK drive readings, the tip radius at each of 13 controls and each strand's integrated normal impulse over that window. The sample includes a separate non-sensor joint regression and the grades of the full official replays. [Fiber grasp recovery evidence](examples/diagnostics/fiber-bundling-09/README.md)

In IKEA 365+, member B moved inside the left gripper during an early collision with member A. With only A's initial orientation restored in a 100-control diagnostic, first contact moved from control 34,942 to 35,039. The released run first loaded the same parts at 35,037. The example includes both uninterrupted pose traces and distinguishes those measurements from the short PhysX contact tests. [Beam placement measurements and reproducible check](examples/diagnostics/ikea365/README.md)

The repository includes complete paired movies for each verified official-reference case. Each recording has its own source revision, input hash, compiler, runtime fingerprint, clock alignment and original target metrics. A 4.4 MB archive can restore the exact recorded code and controls for all eleven official cases and five independent Astra cases. [Official-reference recordings and restore command](examples/reference/README.md)

Across recorded seed-zero runs, the PhysX port has passed the published controls for Cast Coil 05/06, Lock Picking 04, Slotted Post Ring 02, Clock Assembling 01, Orbits 01, Blanket Flatten 04, Blanket Fold 01, 3D Buzz Wire 02, Hedgehog in Cage 06 and Interlocked Claws 08. These eleven passes span several frozen revisions and hosts. Hedgehog 06 and Claws 08 both passed on an RTX PRO 6000. Their separate RTX 5090 reference runs exhausted the controls with insufficient continuous settling time.

With the released 3.14.0 compiler, PGS on Cast Coil 05 reduced the final relative position error from 113.470 to 0.777 mm on the official controls. With either camera setting the L40 run ended at 0.4975 s of continuous settling and grade 0. The last blocked 400 Hz tick measured 4.966170 mm of robot clearance against the required 5 mm. The archived 3.12.0 run passed. [3.14.0 movie, crossing times and geometry](examples/diagnostics/cast-coil-05/README.md)

Cast Coil 05 also passed on L40 using the same 3.14.0 compiler. Its 23 gold and 15 silver collision geometries have the same published normal response as the 37 workpiece geometries in Coil 06. Applying the original lower-bound normal stiffness and damping to these 38 geometries with PGS gave grade 1 at control 8,832. Final relative translation error was 0.820 mm and the unmodified grader measured 0.5000 s of continuous settling. The upper and lower four-camera recordings both replay the official actions and both pass. [Successful 3.14.0 movie](examples/reference/cast-coil-05-contact-response.mp4) · [Material parameters, runtime and verdicts](examples/reference/cast-coil-05-contact-response.json)

Two further Coil 05 replays used the same public commit `8b8afa4` and identical official controls. The L40 replay passed and matched every field at all 8,833 recorded boundaries of the paired movie. The RTX 5090 replay earned grade 0 with 0.4975 s of continuous settling. Reconstructing the clearance at control 8,812 gave 5.049429 mm for L40 and 4.934792 mm for RTX 5090 against the 5 mm threshold. The first recorded cross-host difference occurred at control 375 when both hands acquired their pieces. [Public replays and reconstructed silver-piece clearance](examples/reference/cast-coil-05-contact-response.json)

Cast Coil 06 also passed all 8,688 official controls with the released 3.14.0 model compiler on RTX 5090 and L40. In the recorded 5090 run the final relative position error was 0.112 mm. The public L40 replay measured 0.105 mm. Both met the original continuous 0.5000 s settling condition. Their requested controls agreed at every row, and their state records first differed at row 445. On RTX 5090, public commit `53718d2` independently repeated the 0.5000 s pass. All 8,689 state boundaries, including the 670 records with grader metrics, matched the first 5090 run. Each recording had 669 simultaneous four-camera frames and one separate terminal frame from each engine. The paired movie shows the first 5090 run. [Paired movie](examples/reference/cast-coil-06-contact-response.mp4) · [Compiler, contact parameters and both scores](examples/reference/cast-coil-06-contact-response.json)

Horseshoe Ring 01 passed independently under GPT-6.2 Astra Extra High on the target. The target reproduced the model's 1,073 controls in two fresh runs. The native engine's single strict replay of those controls scored 0 with 0.265 s of stable time. The movie aligns all 84 frames of each recording by physical time. [Paired video](examples/horseshoe-ring-01-astra.mp4) · [Action archive](examples/horseshoe-ring-01-astra.npz) · [Results and checksums](examples/horseshoe-ring-01-astra.json) · [Reproduction and debugging guide](MIGRATION_PLAYBOOK.md)

Interlocked Claws 10 passed independently under the same model on an RTX PRO 6000. Isaac Sim passed at action 1,619 in the model episode, both fresh repeats and the public product replay. Released RoboARC passed at action 1,412 while the model's recorded controls still held the target. The public product reproduced every recorded joint position, velocity and effort at 1,620 boundaries and every pose and twist at 126 object samples. [Paired video](examples/interlocked-claws-10-astra.mp4) · [Action archive](examples/interlocked-claws-10-astra.npz) · [Results and checksums](examples/interlocked-claws-10-astra.json)

Three additional seed-zero tasks passed under independent GPT-6.2 Astra Extra High control in Isaac Sim.

| Task | Submitted controls | Isaac time | Isaac grade | Native grade with the same controls |
|---|---:|---:|---:|---:|
| [Interlocked Claws 12](examples/interlocked-claws-12-astra.json) | 1,517 | 37.915 s | 1 | 0 |
| [Rope Threading 06](examples/rope-threading-06-astra.json) | 3,438 | 137.520 s | 1 | 0 |
| [Rope Threading 07](examples/rope-threading-07-astra.json) | 2,443 | 97.720 s | 1 | 0 |

The Claws 12 and Rope 07 actions also passed through the public replay entry on L40. On Rope 07 all 2,444 recorded boundaries matched the original episode in joint position, velocity, effort and grasp state. The 307 shared rope-tension samples and 63 complete grading records matched exactly. Rope 07 also passed twice from fresh resets on the recorded runtime, executing all 2,443 submitted controls both times. The Rope 07 video pairs 307 physical times. The upper row shows MuJoCo replaying the model's submitted actions. The lower row shows the original Isaac Sim execution. [Rope 07 video](examples/rope-threading-07-astra.mp4) · [Rope 07 actions](examples/rope-threading-07-astra.npz) · [Migration playbook](MIGRATION_PLAYBOOK.md)

Rope 06 passed on the public RTX 5090 entry at action 3,438. Joint position, velocity, effort and grasp state matched the independent episode at all 3,439 boundaries. All 431 shared object pose, twist and rope-tension samples and all 87 shared grading records matched. The float32 archive differs from the original submitted commands by at most 1.20 × 10⁻⁷ per component. Two fresh runs on the original runtime reproduced the terminal score and the entire decompressed fingertip stream (220,033 records). The four-camera movie pairs all 431 physical times, with native replay above and the independent target episode below. [Paired movie](examples/rope-threading-06-astra.mp4) · [Submitted actions](examples/rope-threading-06-astra.npz) · [Metrics and hashes](examples/rope-threading-06-astra.json)

Bed Bolt 03 uses a PhysX mimic joint for the released linear thread lead, a passive spindle friction drive, and pair-specific shank contact materials. Its four-camera diagnostic replay uses the official controls. The target seated the bolt and ended with 0.0575 s of the required 0.5000 s of continuous stability. Its original grade was 0. The case includes the native and target measurements at all 200 terminal grading ticks. [Paired movie and comparison](examples/diagnostics/bed-bolt-03/README.md)

## Initial 30-task baseline and subsequent passes

This run uses the 30 published seed-zero privileged action archives in RoboARC at `f74441ed963badb984ee49b5452a047dcaf8f848`. The native verifier passed both replays for all 30 tasks. Isaac Sim passed 3 of 30 using the same commands and the original terminal rules. The table counts one reference per task. The final column gives the verified migration method across all recorded runs and links the supporting evidence. Open cases have yet to pass a complete seed-zero run. Both engines replayed the published references without model inference.

The native and target simulators each start from their own reset. The target integrates its own robot and task state. The three blanket tasks couple the Newton VBD material solver to PhysX. The target grade uses the observed result at the native stopping rule or action horizon. IKEA includes its specified one-second settling interval. The original-replay columns end at the original stopping rule. The last column also recognizes separately submitted corrected controls, including explicit holds verified by the original grader.

Locate the raw traces and archived source in `isaac/<task>/` within the experiment directory. Each paired recording is under `media/pair-runs/<task>/<recording>/`. The recording ID identifies the exact source and target media selected for this validation. The full source-tree digest can be read from the recorded code identity or the source zip.

| Task | Official actions | Executed in Isaac | Native | Isaac | Common frames | Paired recording | Verified migration |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cast-coil-05` | 8,832 | 8,832 | 1 | 0 | 681 | `b07d1fe7684041a33e04` | [Official replay](examples/reference/cast-coil-05.json) |
| `cast-coil-06` | 8,688 | 8,688 | 1 | 0 | 669 | `593509884506343420d3` | [Official replay](examples/reference/cast-coil-06.json) |
| `cast-keyhole-03` | 12,202 | 12,202 | 1 | 0 | 719 | `2e8af032df69650c9021` | [Astra + reference](examples/corrected/cast-keyhole-03.json) |
| `cast-keyhole-05` | 14,587 | 14,587 | 1 | 0 | 695 | `0c7a617593e6ba1f5ac1` | [Reference + script](examples/corrected/cast-keyhole-05.json) |
| `horseshoe-ring-01` | 11,519 | 11,519 | 1 | 0 | 721 | `a61ddead1cb63f825cc4` | [Independent Astra](examples/horseshoe-ring-01-astra.json) |
| `interlocked-claws-08` | 4,277 | 4,277 | 1 | 0 | 535 | `8aa8e74dcce1a654e7b1` | [Official replay](examples/reference/interlocked-claws-08.json) |
| `interlocked-claws-10` | 6,221 | 6,221 | 1 | 0 | 691 | `117ad5152431952e7b6b` | [Independent Astra](examples/interlocked-claws-10-astra.json) |
| `interlocked-claws-12` | 21,116 | 21,116 | 1 | 0 | 704 | `6563e6bb59181c34ac4a` | [Independent Astra](examples/interlocked-claws-12-astra.json) |
| `buzz-wire-3d-02` | 13,094 | 13,094 | 1 | 0 | 690 | `c2bb0fd93d5428a769f4` | [Official replay](examples/reference/buzz-wire-3d-02.json) |
| `hedgehog-in-cage-06` | 2,864 | 2,864 | 1 | 0 | 358 | `6f125a0ec8c633561dc5` | [Official replay](examples/reference/hedgehog-in-cage-06.json) |
| `hedgehog-in-cage-07` | 7,224 | 7,224 | 1 | 0 | 657 | `f5f5b58a7ee84d617c3b` | [Reference + script](examples/corrected/hedgehog-in-cage-07.json) |
| `lock-picking-04` | 19,185 | 19,157 | 1 | 1 | 711 | `91dc67fe4f441f7252d1` | [Official replay](examples/reference/lock-picking-04.json) |
| `bed-bolt-03` | 15,540 | 15,540 | 1 | 0 | 707 | `b24f026ba314db756080` | [Astra + reference](examples/corrected/bed-bolt-03.json) |
| `bed-bolt-05` | 15,310 | 15,310 | 1 | 0 | 696 | `d5f8319acf5362a4f06c` | [Open · diagnostic](examples/diagnostics/bed-bolt-05/README.md) |
| `clock-assembling-01` | 8,047 | 8,047 | 1 | 0 | 671 | `f83b8f801a836c72d724` | [Official replay](examples/reference/clock-assembling-01.json) |
| `ikea-ikea365` | 96,747 | 96,747 | 1 | 0 | 749 | `e7cc02462ce9d8997a75` | [Open · diagnostic](examples/diagnostics/ikea365/README.md) |
| `ikea-kyrre` | 733,558 | 733,558 | 1 | 0 | 751 | `5dee953ad3e49da9069d` | Open |
| `ikea-stegesund` | 379,529 | 379,529 | 1 | 0 | 751 | `d22098b1ab3033fb00ee` | [Open · diagnostic](examples/diagnostics/stegesund/README.md) |
| `ikea-svallet` | 69,414 | 69,414 | 1 | 0 | 744 | `bea8e52f33ae1be79835` | Open |
| `knot-untying-05` | 2,391 | 2,391 | 1 | 0 | 299 | `d384cb286c452632ca06` | [Reference + script](examples/corrected/knot-untying-05.json) |
| `knot-untying-07` | 7,419 | 7,419 | 1 | 0 | 675 | `dc6319a8eec4f10869ee` | [Open · diagnostic](examples/diagnostics/knot-untying-07/README.md) |
| `orbits-01` | 3,330 | 3,330 | 1 | 0 | 417 | `53076b2b3d1267457111` | [Official replay](examples/reference/orbits-01.json) |
| `slotted-post-ring-02` | 969 | 969 | 1 | 1 | 122 | `192f436dad2d6e64406a` | [Official replay](examples/reference/slotted-post-ring-02.json) |
| `fiber-bundling-09` | 14,514 | 7,860 | 1 | 0 | 375 | `47c57bdc9cbe035c633f` | [Open · diagnostic](examples/diagnostics/fiber-bundling-09/README.md) |
| `rope-threading-06` | 5,543 | 5,543 | 1 | 0 | 694 | `c7912022043d23c3b46b` | [Independent Astra](examples/rope-threading-06-astra.json) |
| `rope-threading-07` | 4,685 | 4,685 | 1 | 0 | 671 | `c8955bb5ae549f35c447` | [Independent Astra](examples/rope-threading-07-astra.json) |
| `wire-splicing-01` | 14,882 | 14,882 | 1 | 0 | 709 | `e37349327f126804680f` | [Open · diagnostic](examples/diagnostics/wire-splicing-01/README.md) |
| `blanket-flatten-04` | 3,447 | 3,447 | 1 | 0 | 431 | `3bb105a168986f3e88eb` | [Official replay](examples/reference/blanket-flatten-04.json) |
| `blanket-fold-01` | 884 | 861 | 1 | 1 | 108 | `28c9b8e6ab72315c487f` | [Official replay](examples/reference/blanket-fold-01.json) |
| `blanket-fold-04` | 7,654 | 7,654 | 1 | 0 | 697 | `b73a3c2dc911c1892c74` | [Open · diagnostic](examples/diagnostics/blanket-fold-04/README.md) |

Each image in the paired recording comes from the matching physical clock. The full timeline also includes unmatched observations and labels the absent side. Some contact histories vary across hardware. Per-run source snapshots and separate historical recordings identify the physical conditions actually tested.

See [the replay commands](../README.md#roboarc-lite-official-reference-replays) and [the recording layout](media/README.md).

## Corrected controls across physics configurations

The same seed-zero action archives were also replayed on RTX PRO 6000 with the default physics from commit `ddde39d`. Both the action hashes and executed lengths were checked. None of the three default-physics episodes reached success before exhausting the submitted controls. Use `roboarc-lite replay-example` to run the published configuration for each case. [Grading and configuration checksums](examples/corrected/default-physics-comparison.json) · [Commands and movies](examples/corrected/README.md)

| Task | Submitted rows | Default Isaac grade | Recorded Isaac grade | Default final observation |
| --- | ---: | ---: | ---: | --- |
| Cast Keyhole 03 | 12,421 | 0 | 1 | Silver keyhole outside the target |
| Hedgehog in Cage 07 | 7,242 | 0 | 1 | Owl outside the target, four contact events pending review |
| Knot Untying 05 | 2,871 | 0 | 1 | Rope failed the planar-clear and table-support checks, peak speed 6.207 mm/s |
