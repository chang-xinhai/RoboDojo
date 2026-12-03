# Official-reference recordings

Both panels follow the same released seed-zero controls. The upper panel runs released RoboARC and the lower panel runs the corresponding RoboExact Isaac Sim port. Each engine received grade 1 for each recording listed below. The runtime and compiler are identified separately for each recording.

| Task | Target controls | Target time (s) | Matched / full video frames | Evidence |
| --- | ---: | ---: | ---: | --- |
| [blanket-flatten-04](blanket-flatten-04.mp4) | 2,235 | 55.8525 | 280 / 433 | [Both scores, original metrics and checksums](blanket-flatten-04.json) |
| [blanket-fold-01](blanket-fold-01.mp4) | 862 | 21.5400 | 108 / 113 | [Both scores, original metrics and checksums](blanket-fold-01.json) |
| [buzz-wire-3d-02](buzz-wire-3d-02.mp4) | 13,094 | 327.3300 | 690 / 692 | [Both scores, original metrics and checksums](buzz-wire-3d-02.json) |
| [cast-coil-05](cast-coil-05.mp4) | 8,832 | 220.8000 | 681 / 681 | [Both scores, original metrics and checksums](cast-coil-05.json) |
| [cast-coil-06](cast-coil-06.mp4) | 8,688 | 217.1975 | 669 / 671 | [Both scores, original metrics and checksums](cast-coil-06.json) |
| [clock-assembling-01](clock-assembling-01.mp4) | 8,046 | 201.1500 | 671 / 673 | [Both scores, original metrics and checksums](clock-assembling-01.json) |
| [hedgehog-in-cage-06](hedgehog-in-cage-06.mp4) | 2,864 | 71.5875 | 358 / 360 | [Both scores, original metrics and checksums](hedgehog-in-cage-06.json) |
| [interlocked-claws-08](interlocked-claws-08.mp4) | 4,252 | 106.2775 | 532 / 537 | [Both scores, original metrics and checksums](interlocked-claws-08.json) |
| [lock-picking-04](lock-picking-04.mp4) | 19,161 | 479.0075 | 710 / 712 | [Both scores, original metrics and checksums](lock-picking-04.json) |
| [orbits-01](orbits-01.mp4) | 3,330 | 83.2375 | 417 / 419 | [Both scores, original metrics and checksums](orbits-01.json) |
| [slotted-post-ring-02](slotted-post-ring-02.mp4) | 969 | 24.2075 | 122 / 124 | [Both scores, original metrics and checksums](slotted-post-ring-02.json) |

The additional Cast Coil 06 recording uses the 3.14.0 compiler. RoboARC and the recorded 5090 port each passed. The public L40 port independently passed after all 8,688 controls. The original 3.12.0 recording remains in the table above. [3.14.0 paired movie](cast-coil-06-contact-response.mp4) · [3.14.0 runs and material readback](cast-coil-06-contact-response.json)

The full movie includes both measured endpoints when the two engines finish at different times. Records report the number of paired samples separately from the number of frames in the complete timeline.

To recover the exact recorded port source and inputs for a case, run the following from the repository root using Python 3.9 or later. The command verifies every file against its recorded SHA-256 before publishing the destination directory.

```sh
python scripts/roboarc_lite/examples/recorded-runtimes.pyz cast-coil-06 reference /tmp/coil06-recording
```

The destination contains the source tree under `runtime/`, the original `actions.npz` and the run identity in `record.json`. Use the recorded compiler and Isaac Sim 6.2. The same archive accepts `independent` for a successful Astra case and `corrected` for a successful reference-assisted trajectory. [Corrected recordings](../corrected/README.md) [Validation results](../../VALIDATION.md) · [Migration playbook](../../MIGRATION_PLAYBOOK.md)
