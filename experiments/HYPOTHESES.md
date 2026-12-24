# Hypothesis per experiment

Manuscript section 7 states the hypotheses H1-H8 with refutation clauses. This
file maps every matrix id to the hypothesis it serves and to the contrast that
is read. Primary contrasts (declared before running) are marked **P**.

| Id | Arm | Serves | Contrast read |
|---|---|---|---|
| E00 | baseline, hard target | all | reference |
| E01 | boundary-weighted hard target, no scaling | H3 | E03-E01 |
| E02 | geometry posterior, no scaling | H3 | E03-E02 |
| E03 | teacher posterior, no scaling | H3, H2 | E04-E03 |
| E04 | teacher posterior + scaling, task-only (beta=0) | H2 | **P** E06-E04, **P** E05-E04 |
| E05 | teacher posterior + scaling, explicit-only (alpha detached in BCE and Dice; identity term kept) | H2 | **P** E05-E04, E06-E05 |
| E06 | full CRISP | H1-H8 | **P** E06-E00 (H1) |
| E07 | geometry posterior + full projection | H3, H6 | E06-E07, E07-E02 |
| E08 | t* = y + full projection | H3 | E06-E08 |
| E09 | lambda = 0 (teacher and boundary weighting off together) | completeness | E06-E09 (not a matched control) |
| T01/T02/T03 | source-only UACANet-L / Polyp-PVT / PraNet (seed 2031) | all teacher arms | teacher quality on source val |
| E10 | full CRISP with the public teachers (exposure not verifiable) | H6 (i) | E10-E06 |
| E11 | equal averaging, M=2 | H6 (ii) | E06-E11 |
| E12/E13 | M=3 weighted / entropy-only, on U-Net (T03 is a PraNet) | H6 (ii) | E12-E13 (agreement term), E12-E06 on U-Net |
| R01-R04 | omission/displacement x correlated/independent | H6 (iii) | Rxx vs E06 and E07 |
| N01/N02 | annotation noise, baseline / CRISP | H7 | N02-N01 vs E06-E00 |
| C01/C02 | margin label smoothing / boundary logit consistency | H4 | E06-C0x |
| C03/C04 | global TS / post-hoc projector head (CRISP's architecture on (F_b, z), hard labels) on frozen E00 | H4 | E06-C0x (calibration metrics only) |
| O01 | E06 projector off (same checkpoint) | H4 | E06off-E06: hard-mask metrics must be identical |
| S-* | one-at-a-time sweeps, source-val selection | H8 | Table sensitivity |
| X01 | second task | scope | protocol only |
