# Priority and budget

GPU-hours are not given here because no run has been timed on the target cluster.
The smoke job writes a lower bound per config (`memory_probe.json`), the pilot the
real time (`epoch_seconds` in `train_log.jsonl`).

| Tier | New runs | Purpose | Gate |
|---|---|---|---|
| 0 | T01, T02 (1 seed) + E00, E03-E07 on PraNet x 3 seeds = 20 | Source-only teachers, then the pilot | pipeline works; T01/T02 are competitive on source validation |
| S | 14 configs x 3 seeds = 42 | Sweeps; the seven locked settings reuse the E06/E07 pilot | values chosen on source validation only |
| 1 | 20 configs x 5 seeds - 18 pilot runs = 82 | Factorial E00-E09 on U-Net and PraNet | none: the core evidence |
| 2 | E10, E11, E12, E13, R01-R04, N01, N02 x 5 seeds + T03 = 51 | Teacher provenance, aggregation, corruption, annotation noise | T03 competitive |
| 3 | U-Net++ E00/E04/E06 (15), C01/C02 on two hosts (20) = 35, plus C03/C04 post hoc (minutes) | Third host, calibration baselines | |
| 4 | X01 | Second task | protocol only: needs datasets, manifests and an adapter |

About 230 training runs in total. If the sweep changes a locked value, the pilot runs
of E03-E07 no longer match the locked configuration and are trained again (up to 15
more runs); E00 is unaffected.

Disk: two weight files per run (about 125 MB each for PraNet), one full state per
running job, and probability maps for E00/E06: plan for roughly 100 GB.

Decision rule after tier 0 (written before any run):
* Continue whatever the pilot shows: a null E06-E04 effect answers the central question
  and changes the paper's claim, not the protocol (H2 refutation clause).
* Stop and debug only if a sanity check fails: E06 with the projector off has different
  hard-mask metrics (threshold invariance violated), solver bisection fraction or
  endpoint saturation is above 50%, or a run is non-finite.
* T01/T02 are judged against the E00 students on the 145 source-validation images. Do
  not compare them there with the public checkpoints, whose training data include those
  images. No test set may be used for this decision.

Minimum publishable set if the budget is cut: tiers 0 and S, tier 1 on PraNet, E10 and
C04. This keeps H1-H4 and the teacher-provenance answer.
