# Tracking-only training with a wider decoder, and the tracking cost of single-network recovery

**Question.** On BlinkMimic 2 a **recovery training** is a training with the seven recovery options of
`PRESET[recovery]` ([RECOVERY.md](../../RECOVERY.md)); **single-network recovery** is recovery training with the
trainer's one actor network, and **tracking-only** is the same recipe without recovery training
(`PRESET[recovery_control]`). The **tracking error** is the tracking error over the 34 commanded clips, the mean of the
aligned body-position error E (m) over the 34 clips that recovery training uses as commands, in the first-row trials of
those clips (one trial started at the first row of each clip), and the **tracking cost** of a recovery condition is its
tracking error minus that of tracking-only at the same seed and training length. A **wider decoder** has hidden widths
3200, 1600, 800 and 400 in place of the presets' 2048, 1024, 512 and 256 (`--dec_hidden 3200,1600,800,400`). The
[MoE-actor study](../moe_actor/README.md) trained **single-network recovery with a wider decoder** and read its tracking
cost 0.00173 m below that of single-network recovery in the mean over seeds 0 to 4, lower at 4 of the 5 seeds, with the
rule's reading "undecided"; both costs were taken against the same tracking-only training, which has the presets'
decoder. This study trains **tracking-only with a wider decoder** (`PRESET[recovery_control]` plus `--dec_hidden
3200,1600,800,400`) at seeds 0 to 4, 7,000 iterations, and asks: on BlinkMimic 2 at 7,000 iterations, is the tracking
cost of single-network recovery lower with the wider decoder than with the presets' decoder, when each cost is taken
against the tracking-only training with the same decoder? Three quantities are defined here, at one seed, and used by
these names on this page. **g** is the tracking error of tracking-only minus that of tracking-only with a wider decoder;
it is positive when the wider decoder tracks with a lower error in tracking-only training. **The wider decoder's own
tracking cost** is the tracking error of single-network recovery with a wider decoder minus that of tracking-only with a
wider decoder. **The reduction** is the tracking cost of single-network recovery minus the wider decoder's own tracking
cost.

**Answer.**

- **Rules.** The rule on the tracking cost reads "does not lower it": the mean of the reduction over seeds 0 to 4 is
  +0.000854 m, the reduction is positive at 4 seeds and negative at 1 (+0.00111, +0.00316, +0.00112, +0.00047 and
  -0.00158 m), and the rule reads "does not lower it" when the mean is below 0.001 m. The rule on the tracking error of
  tracking-only training reads "does not change it": the mean of g is +0.000874 m, g is positive at all 5 seeds
  (+0.00138, +0.00092, +0.00014, +0.00149 and +0.00043 m), and the rule reads "does not change it" when the mean of g
  lies strictly between -0.001 m and 0.001 m. The answer to the question is no, which the declared rules give when the
  rule on the tracking cost reads "does not lower it". The two rules' readings are readings against declared thresholds,
  not findings of no difference: g is positive at all five seeds, and the study does not say that the wider decoder
  leaves the tracking error of tracking-only training or the tracking cost unchanged (Results).
- **Qualification.** The rule on the tracking cost was declared before the five trainings, but with three of its four
  inputs known: the tracking errors of tracking-only, of single-network recovery and of single-network recovery with a
  wider decoder had been read, and only the tracking error of tracking-only with a wider decoder was not known. Both
  means lie close to a threshold. The mean of the reduction, +0.000854 m, is 0.00015 m below the 0.001 m at which the
  rule would read "undecided". The mean of g, +0.000874 m, is 0.00013 m below the 0.001 m at which, with g positive at
  all five seeds, its rule would read "lowers it by less than 0.003 m".
- **The trainings.** All five reached iteration 7,000 without non-finite values and passed the three declared checks
  before any rollout of them was read (Table 2); the rules are therefore read.
- **What the numbers are made of (description written after the results were known, from declared quantities).** The
  0.00173 m by which single-network recovery with a wider decoder has the lower tracking error in the MoE-actor study's
  five-seed reading (0.001729 m before rounding) is the sum of the mean of g, 0.00087 m, and the mean of the
  reduction, 0.00085 m; about half of it is therefore also there in tracking-only training. g is positive at all five
  seeds. The wider decoder's own tracking cost is positive at every seed (0.00460 to 0.00719 m) and is 0.87 of the
  tracking cost of single-network recovery in the mean (0.00586 against 0.00672 m). The sign of the reduction differs
  between seeds on every reading below. No cause is stated, and no standard error, test or other statistic that the
  declaration did not declare was computed. These trainings neither establish nor exclude a reduction of about
  0.001 m.
- **Per condition, without a rule.** Mean and standard deviation (divisor n - 1) of the five tracking errors:
  tracking-only with a wider decoder 0.02646 and 0.00040 m; tracking-only 0.02734 and 0.00021 m.
- **Second and third readings (exploratory).** On the supplementary reading, the rule on the tracking cost reads
  "does not lower it" (mean of the reduction +0.000257 m, positive at 4 seeds) and the rule on g reads "lowers it by
  less than 0.003 m" (mean of g +0.001048 m, positive at 5 seeds); the answer is no. On the sensitivity reading, which
  changes the rule on the tracking cost only, the rule reads "does not lower it" (mean of the reduction +0.000876 m,
  positive at 3 seeds and negative at 2) and the answer is no.

This study trains BlinkMimic 2 with `python -m blinkmimic2.train`, rolls out the checkpoints with `tools/rollouts.py` on
the scene of the pair study, reads the rollouts with `studies/recovery_pair/readings.py` and
`studies/recovery_pair/groups.py`, and applies the declared rules with a program that is not part of this repository
(the rules program); Tables 3 and 4 hold the per-seed values it reads. The page adds no code. It continues the
[MoE-actor study](../moe_actor/README.md), whose page defines the conditions tracking-only, single-network recovery and
single-network recovery with a wider decoder, R, J, F, the clips completed, the excluded clips, the supplementary
reading and the sensitivity reading (with the [pair study](../recovery_pair/README.md) for R, J, F and E), and it reads
the trainings of those three conditions at seeds 0 to 4 and 7,000 iterations from that study; for the sensitivity
reading it also reads the trainings of single-network recovery of the pair study, of the world-model study
(`studies/world_model`, in a separate pull request of this repository) and of the [observation-normalizer
study](../observation_normalizer/README.md). As on those pages, R counts the 100 placed starts (trials that start with
the robot placed at a low row of a get-up clip) that get up, J those that rejoin their command, F the 100 twins with a
counted fall, and the **clips completed** are the commanded clips (of 34) whose first-row trial reaches the clip's end.
The **excluded clips** are the six get-up clips that recovery training does not use as commands.

**Why the study was made.** In the MoE-actor study, single-network recovery with a wider decoder has a tracking error
0.00173 m below that of single-network recovery in the mean over seeds 0 to 4, and below it at 4 of the 5 seeds (the
reading of that page, "undecided"). Both tracking costs of that reading are taken against the same tracking-only
training, which has the presets' decoder, so the 0.00173 m is the difference between the two conditions' tracking
errors. It does not tell a lower cost of recovery training from a lower tracking error of a larger actor with or
without recovery training. No tracking-only training with the wider decoder existed. This study trains it, so that the
cost of single-network recovery with a wider decoder can be taken against a tracking-only training with the same
decoder.

## Declaration

### Conditions

- **Tracking-only with a wider decoder.** `PRESET[recovery_control]` of [`scripts/presets.sh`](../../scripts/presets.sh)
  with `--ckpt_every 500` and `--dec_hidden 3200,1600,800,400`, the one argument by which single-network recovery with
  a wider decoder differs from single-network recovery. Five trainings, seeds 0 to 4, 7,000 iterations; every other
  argument as in the MoE-actor study's tracking-only trainings of seeds 2 to 4.
- The other three conditions are read from the MoE-actor study, and none is trained again.

| Condition | What it changes, against which preset | Length | Seeds | Trained in this study, or read from |
| --- | --- | --- | --- | --- |
| tracking-only with a wider decoder | `PRESET[recovery_control]` plus `--dec_hidden 3200,1600,800,400` | 7,000 | 0 to 4 | this study (5) |
| tracking-only | `PRESET[recovery_control]` | 7,000 | 0 to 4 | the MoE-actor study's (5) |
| single-network recovery | `PRESET[recovery]` | 7,000 | 0 to 4 | the MoE-actor study's (5); for the sensitivity reading also the pair study's, the world-model study's and the observation-normalizer study's |
| single-network recovery with a wider decoder | `PRESET[recovery]` plus `--dec_hidden 3200,1600,800,400` | 7,000 | 0 to 4 | the MoE-actor study's (5) |

The five trainings of this study ran from revision 806f97fbea35, each on one RTX 4090 with 48 GB, the kind of card of the
MoE-actor study's five trainings of single-network recovery with a wider decoder; a training waits in the queue for such
a card rather than move to another kind. They were submitted one after another in the order of the seeds, with queueing
allowed, and each started when a card was free. Each training's card and host were recorded. Revision 806f97fbea35 is
the revision from which the MoE-actor study's trainings of tracking-only and of single-network recovery at seeds 2 to 4
and its five trainings of single-network recovery with a wider decoder ran; the trainings of tracking-only and of
single-network recovery at seeds 0 and 1 ran from revision 8ad67d9d324c, whose differences the [learning-rate page's
revisions table](../learning_rate_schedule/README.md#results) gives. This branch's base, the observation-normalizer
study's branch, adds to the learning-rate study's branch one trainer option, `--obs_norm_tracking_regime`, in
`src/blinkmimic2/train.py`, `networks.py` and `recovery.py`; it is off by default, and none of the five trainings passes
it. Revision 806f97fbea35 has `src/` and `tools/` identical, file by file, to those of the learning-rate study's branch
(the learning-rate page's revisions table); the observation-normalizer page states that without the option the trainer
runs the statements it ran before.

### Readings

The [MoE-actor study page](../moe_actor/README.md#readings) and the [pair-study page](../recovery_pair/README.md) define
R, J, F, E, the tracking error over the 34 commanded clips, the excluded clips, the sensitivity reading and the
supplementary value. As in the learning-rate study and the observation-normalizer study, the tracking error of a
training is read at its last checkpoint as the mean of three sets of first-row rollouts, R as the mean of its three
sets, and the supplementary value from one set at each of the checkpoints 500 and 1,000 iterations before the last
(6,500 and 6,000). The tracking errors of the other three conditions are the values the MoE-actor study read. This page
adds:

- **g, the wider decoder's own tracking cost and the reduction**, as defined under Question, in metres, each at one
  seed. Every rule is applied to values that are not rounded.
- **Sensitivity reading, here.** The value of single-network recovery at a seed (its tracking error, and so its
  tracking cost) is replaced by the mean over its trainings with identical arguments that have a reading from three
  sets of rollouts on RTX 3090 cards: four trainings at seeds 0 and 1 (the MoE-actor study's, the pair study's, the
  world-model study's and the observation-normalizer study's) and two at seeds 2 to 4 (the MoE-actor study's and the
  observation-normalizer study's). Trainings of single-network recovery with arguments that differ from these only in
  the interval between checkpoints, made for speed measurements, and with no such reading, are not included.
  Tracking-only keeps one value per seed. Only single-network recovery is replaced, so the rule on g reads the same
  values as in the declared reading.

### Decision rules

The declaration was written before any of this study's trainings was started. The three checks, the rules, the answer,
the rule on trainings that do not end and what is reported without a rule are quoted below in its order. References to
other studies and to the question's number are replaced by words in square brackets or left out; the words "new" and
"now" are left out; where the declaration names the person who decides, a passive form stands ("is decided and
recorded", "is decided separately"). The sentences of what is reported without a rule that list the trainings of the
sensitivity reading and give its known part are left out, marked [...]; they are given under Readings above and under
"What was known beforehand" below.

> **Checks before a training is read.** (a) It reached iteration 7,000 without non-finite values. (b) Its stored
> arguments (`args.json`) hold `dec_hidden` "3200,1600,800,400", and every other stored argument except the seed and
> the log folder equals that of the [MoE-actor study's] tracking-only training of seed 2, which ran from the same
> revision. (c) Its actor has the number of parameters of the actor of single-network recovery with a wider decoder
> at the same seed, counted from the two checkpoints in one way. A training that fails (a) is treated as the rule on
> trainings that do not end says. Checks (b) and (c) are made on the stored arguments and the checkpoint before any
> rollout of the training is read. If (b) or (c) fails for a training, the difference is reported and its source is
> named, and whether the training is read is decided and recorded before any rollout of it is read. If a training
> is not read, no rule is read and the values of the remaining seeds are reported without a rule.
>
> **Rules.**
>
> - *Tracking cost* [the MoE-actor study's five-seed reading with its thresholds unchanged, the wider decoder's cost
>   taken against its own tracking-only training]. The wider decoder "lowers the tracking cost" if the mean of the
>   reduction over seeds 0 to 4 is 0.003 m or more and the reduction is positive at four or five seeds. It "does not
>   lower it" if the mean is below 0.001 m. Otherwise the reading is "undecided".
> - *Tracking error of tracking-only training* [the form of the observation-normalizer study's rule, on g; "it" is the
>   tracking error of tracking-only training]. The wider decoder "lowers it" if the mean of g is 0.003 m or more and g
>   is positive at four or five seeds. It "lowers it by less than 0.003 m" if the mean of g is at least 0.001 m and
>   below 0.003 m and g is positive at all five seeds. It "raises it" if the mean of g is -0.003 m or less and g is
>   negative at four or five seeds, and "raises it by less than 0.003 m" if the mean of g is above -0.003 m and at
>   most -0.001 m and g is negative at all five seeds. It "does not change it" if the mean of g lies strictly between
>   -0.001 m and 0.001 m. Otherwise the reading is "undecided".
> - *Answer to [the question].* Yes if the wider decoder "lowers the tracking cost"; no if it "does not lower it";
>   undecided otherwise. The two rules read different quantities and cannot contradict each other. The answer is read
>   from the first only; the second says how much of a difference between the two decoders' tracking errors in
>   recovery training is also there in tracking-only training.
> - *Trainings that do not end.* A training that ends on non-finite values is reported and not replaced. A training
>   that the cluster stops before iteration 7,000 without a non-finite value in its log (a job killed, a host that
>   fails) is reported; the trainer cannot continue it, and launching that seed again is decided separately. The
>   rules are read only if all five trainings reach iteration 7,000; otherwise no rule is read and the values of the
>   remaining seeds are reported without a rule.
>
> **Reported without a rule.** Per seed, the tracking error of tracking-only with a wider decoder in each of its three
> sets and their mean, g, the wider decoder's own tracking cost and the reduction; the mean and the standard deviation
> of the five tracking errors beside those of the five tracking-only trainings; R, J, F, the clips completed and the
> six excluded clips; the seconds per iteration; each rule read a second time on the supplementary reading, and a
> third time with the value of single-network recovery at a seed replaced by the mean over its completed trainings with
> identical arguments at that seed that have a reading from three sets of rollouts on RTX 3090 cards (the sensitivity
> reading). [...] The second and third readings are exploratory.

**What was known beforehand, and what the rules could read.** Three of the four conditions of the reduction had been
trained and read before this study's trainings, so the outcome depends on the five tracking errors of tracking-only
with a wider decoder only. At seeds 0 to 4 the tracking error is 0.02744, 0.02732, 0.02716, 0.02763 and 0.02713 m for
tracking-only; the tracking cost is 0.00674, 0.00844, 0.00572, 0.00766 and 0.00503 m for single-network recovery; and
the tracking error is 0.03169, 0.03168, 0.03162, 0.03333 and 0.03331 m for single-network recovery with a wider
decoder (the MoE-actor study's page). The reduction at a seed is therefore +0.00249, +0.00408, +0.00126, +0.00196 and
-0.00115 m minus g, and its mean is 0.00173 m (0.001729 m before rounding) minus the mean of g. The rule on the tracking
cost reads "does not lower it" if the mean of g is above 0.000729 m. It can read "lowers the tracking cost" only if the
mean of g is -0.001271 m or less, that is, only if tracking-only training tracks worse with the wider decoder, and then
only if the reduction is also positive at four or five seeds. In between it reads "undecided". The rule on the tracking
cost was declared before the five trainings but with three of its four inputs known, and its outcome is reported with
that qualification. The rule on g has one known input per seed, the tracking error of tracking-only. On the
sensitivity reading the known part of the reduction is +0.00278, +0.00276, +0.00206, +0.00122 and -0.00007 m, and the
mean of the reduction is 0.00175 m minus the mean of g.

**Changes to the declaration, and what happened beside it.**

- **Changes before the launch (after an independent check of the declaration and of the preparation).** The declaration
  was clarified on these points: when checks (b) and (c) are made and decided; what is done with trainings that the
  cluster stops; the sentence that the two rules read different quantities; the two break-points, which are given to six
  decimals with the condition on the number of seeds; which trainings enter the sensitivity reading and its known part;
  the revision of the trainings of single-network recovery at seeds 0 and 1; the spread of repeated trainings (0.0031 m,
  corrected from 0.0032 m) and the width of the five tracking-only trainings with the decaying schedule of the
  learning-rate study (0.0020 m, corrected from 0.0021 m); the tracking-only values of the pair study. No threshold and
  no rule's wording was changed. The declaration states the actor's parameter counts in checkpoints that existed:
  14,267,645 for single-network recovery with a wider decoder (seed 0) and 9,116,477 for both tracking-only and
  single-network recovery (seed 2), so the recovery options do not change the actor's shape and check (c) can hold.
- **The rules program.** The program that applies the rules, with its 40 tests, was finished and tested before the
  five trainings were launched. Before it ran on the readings, its files were compared with the copy written down when
  it was finished; they were equal.
- **Checks (b) and (c) before the rollouts.** Each training's checks were made on the stored arguments and the
  checkpoint and their outcome was written down before the rollouts of that training were launched. All five passed,
  so no decision on reading a training was needed.
- **After the independent check of the results (no number or reading changed).** The check raised three points. Two
  concerned only the study's factual record, which is not part of this repository: a time given in it, which was
  corrected, and the names of program keys quoted in it, which were kept with the term for each. The third pointed to
  the code with which the rollouts were made: the table of code revisions of the rollouts behind every reading used
  (Results) was added after it. The revisions table of the [MoE-actor page](../moe_actor/README.md#results) already
  gives the revision of the rollouts of its trainings.

## Commands, in order

Run from the repository root, in this repository's environment. `RUNS`, `STUDY`, `OUT`, `DIR`, `NAME`, `S`, `SCENE`,
`NABLAMIMIC`, `READER` and the revision variables are those of [the MoE-actor study
page](../moe_actor/README.md#commands-in-order); `BONES_LIB` is the pair study's `--bones_lib` string. After the first
line, `...` stands for the common options `--log_dir $RUNS/NAME --seed $S --bones_list= --motion_dir $DIR --bones_lib
$BONES_LIB`.

1. **Trainings**, each on one 48 GB RTX 4090, seeds 0 to 4, submitted one after another in the order of the seeds, from
   revision 806f97fbea35:

   ```bash
   source scripts/presets.sh
   python -m blinkmimic2.train --log_dir $RUNS/NAME --seed $S --bones_list= --motion_dir $DIR \
       --bones_lib $BONES_LIB ${PRESET[recovery_control]} --ckpt_every 500 \
       --dec_hidden 3200,1600,800,400   # tracking-only with a wider decoder
   ```

   The stored `args.json` of each training holds `"dec_hidden": "3200,1600,800,400"`, `"iterations": 7000` and
   `"ckpt_every": 500`.
2. **The three checks**, on the CPU, by a program that is not part of this repository, one job per training after the
   training ended and before any rollout of it. In a checkpoint, `pi_live` is the actor's weights as the optimizer
   updates them and `pi` their exponential moving average, which the rollouts use. From `last.pt`, the training's
   last checkpoint in its `--log_dir`, and from the logged rows in `train_log.csv`: that iteration 7,000 was reached
   and that every floating tensor of `pi`, `pi_live`, the world model and the critic and every logged value is finite,
   and that the last logged row counts no non-finite update (a). From `args.json`: that `dec_hidden` is
   "3200,1600,800,400" and that the other stored arguments, except the seed and the log folder, equal those of the
   MoE-actor study's tracking-only training of seed 2 (b). From `ckpt_007000.pt`, the checkpoint of iteration 7,000:
   the number of weights and biases of the encoder and decoder in the state dict `pi` (normalizer buffers not counted),
   against the same count for the MoE-actor study's single-network recovery with a wider decoder at the same seed,
   with `pi_live` of `last.pt` as a second count (c). Table 2 holds its values.
3. **Rollouts**, as step 2 of the MoE-actor study page, unchanged, with `tools/rollouts.py` of revision 806f97fbea35
   (the revision that trained the checkpoints), on one 24 GB RTX 3090 per batch, six rollout processes at once: per
   training one batch of three sets at the last checkpoint (7000) and one batch of one set at each of the checkpoints
   6000 and 6500, on the pair study's scene as it is.
4. **Readings**, as step 3 of that page, unchanged, on the CPU, with `READER` at 33125c24b8e6 and `NABLAMIMIC` at
   369a2833050b; the checkpoints 6000 and 6500 are read one set each, passed to `groups.py` as a single `--set`.
5. **Rules**, as step 4 of that page, from the values of Tables 3 and 4.

## What the study does not show

- **One condition trained.** Only tracking-only with a wider decoder was trained for this study, after the three
  conditions it is compared with had been trained and read, from the code revision of single-network recovery with a
  wider decoder and on the same kind of card.
- **One training per condition and seed.** Repeated trainings of single-network recovery with identical arguments end up
  to 0.0031 m apart at one seed (the MoE-actor study), and that spread is in the reduction whatever this study's
  trainings give. Single-network recovery with a wider decoder has one training per seed, so its own spread is not
  known. The two break-points of the rule on the tracking cost are 0.002 m apart. The five tracking-only trainings
  lie about 0.0005 m apart (0.02713 to 0.02763 m), and the five tracking-only trainings with the decaying schedule of
  the learning-rate study, on two kinds of card, 0.0020 m (0.02634 to 0.02836 m). Written after the results were
  known: the five trainings of tracking-only with a wider decoder lie between 0.02606 and 0.02702 m.
- **Two revisions.** The trainings of tracking-only and of single-network recovery at seeds 0 and 1 ran from revision
  8ad67d9d324c, the others (this study's five, tracking-only and single-network recovery at seeds 2 to 4, and
  single-network recovery with a wider decoder) from 806f97fbea35. The rollouts of tracking-only and of
  single-network recovery at seeds 0 and 1 were made with that revision's code: the rollout tool's two files,
  `tools/rollouts.py` and `tools/evaluate.py`, are identical in both revisions' code, but the trainer modules that the
  tool imports are not (`env.py` and `networks.py`; Results). The revisions table of the MoE-actor page describes the
  differences as other names in the code of the MoE actor and says that no cited value depends on them; this study did
  not test that. The sensitivity reading uses rollouts made with the code of five revisions in all.
- **One length and one wider decoder.** 7,000 iterations; one set of widths.
- **No tracking-only counterpart of the MoE conditions.** MoE recovery with full-width experts (the MoE-actor study)
  has no tracking-only training with the same actor, so its tracking cost is not read against one.
- **One host and one kind of card.** All five trainings ran on one host machine and one kind of card (RTX 4090,
  49,140 MiB, 450 W power limit); each training's device was read once, 38 to 58 seconds after its job started.
- **The independent check.** An independent check recomputed every tracking error, R, g, the wider decoder's own
  tracking cost, the reduction, both rules, the answer, the second and third readings and the standard deviations from
  the reading files of each set, with a program of its own, and agreed with every value and rule reading. It raised
  three points, none of which changed a number or a reading: two about the study's factual record and one about the code
  of the rollouts (Changes to the declaration). It did not count the actor's parameters (it read check (c) from the
  output of the checks), did not read or run the rules program or its tests, did not run any rollout or reading again,
  did not load the checkpoints, and compared the reading procedure for three of the five trainings (seeds 0, 3 and 4)
  with that of readings of the conditions it is compared with, not with all of them.
- **Simulation only.** The readings are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.

## Results

**Revisions and cards.** The last column says, from a byte comparison of `tools/` and `src/blinkmimic2/`, how the code
of each revision differs from that of revision 806f97fbea35, which is the code of this branch's `src/` and `tools/`
without the observation-normalizer study's option. The last row is a revision of NablaMimic.

| Revision that ran | What it trained, computed or read | How its code differs from 806f97fbea35's |
| --- | --- | --- |
| 806f97fbea35 | This study's five trainings and their rollouts; the MoE-actor study's trainings of tracking-only and of single-network recovery at seeds 2 to 4 and of single-network recovery with a wider decoder at seeds 0 to 4, and their rollouts | none |
| 8ad67d9d324c | The MoE-actor study's trainings of tracking-only and of single-network recovery at seeds 0 and 1, and their rollouts | `tools/` is identical; of `src/blinkmimic2`, `buffer.py`, `env.py`, `moe.py`, `networks.py` and `train.py` differ (`env.py` and `networks.py` are imported by `tools/rollouts.py`) |
| 2c6bdaba13dc | The observation-normalizer study's trainings of single-network recovery and their rollouts (sensitivity reading) | `tools/` is identical; of `src/blinkmimic2`, `networks.py`, `recovery.py` and `train.py` differ (the option, off by default; `networks.py` is imported by `tools/rollouts.py`) |
| f29424a6666c, e692ba9baac8; rollouts at 33125c24b8e6 and e692ba9baac8 | The pair study's and the world-model study's trainings of single-network recovery at seeds 0 and 1 and their rollouts (sensitivity reading) | `tools/` has one more file, `world_model_error.py`; of `src/blinkmimic2`, `buffer.py`, `env.py`, `mdp.py`, `networks.py`, `recovery.py` and `train.py` differ, and `moe.py` exists only in 806f97fbea35's (`env.py`, `mdp.py` and `networks.py` are imported by `tools/rollouts.py`) |
| 33125c24b8e6 | `readings.py` and `groups.py` for every reading of this study's trainings | `readings.py` is this branch's; `groups.py` differs from this branch's only in its module docstring, and `pair.json` in one sentence of the text that defines E; no change of behaviour |
| 369a2833050b | NablaMimic's `studies/recovery/readings_core.py`, which `readings.py` calls at every reading | none, as on the learning-rate page |

`tools/rollouts.py` and `tools/evaluate.py` are identical in all of these code revisions. The modules of `blinkmimic2`
that `tools/rollouts.py` imports are `dr.py`, `env.py`, `kinematics.py`, `mdp.py`, `motion.py`, `networks.py`,
`robot.py` and `rotations.py`. The rollouts behind the readings of this study's trainings, and of the MoE-actor study's
tracking-only and single-network recovery at seeds 2 to 4 and its single-network recovery with a wider decoder, were
made with the code of 806f97fbea35; those of tracking-only and of single-network recovery at seeds 0 and 1 with the code
of 8ad67d9d324c. The sensitivity reading adds rollouts made with the code of 2c6bdaba13dc, 33125c24b8e6 (the pair
study's trainings) and e692ba9baac8 (the world-model study's trainings). The revisions table of the MoE-actor page
describes the differences of 8ad67d9d324c, f29424a6666c and e692ba9baac8, from a diff restricted to the code that the
commands execute, as differences on which no cited value depends or that do not change behaviour, and the
observation-normalizer page says that without its option the trainer runs the statements it ran before. This study did
not test whether any of these differences changes a reading.

The five trainings, their rollouts and their readings ran: each training exited with code 0 at iteration 7,000, every
floating tensor of its last checkpoint and every logged value is finite, and the last logged row counts no non-finite
update. All ten batches of rollouts (the last checkpoint with three sets, and the checkpoints 6,000 and 6,500 with one
set each, per training) ended with every rollout made (9 and 6 rollouts per batch, none failed), and all 15 readings
(three checkpoints per training) ended with return code 0. The rollouts ran on RTX 3090 cards with 24,576 MiB at a 350 W
power limit, on the pair study's scene used as it is. The stored arguments of the five trainings differ from those of
the MoE-actor study's tracking-only training of seed 2 only in `dec_hidden` and the log folder, and, at seeds 0, 1, 3
and 4, the seed.

Table 1 gives each training's seconds per iteration (two ways: the difference of the file times of the checkpoints at
7,000 and 500 iterations divided by 6,500, and the trainer's logged wall-clock time between the last two logged rows
divided by their 100 iterations) and card memory peak; all five ran on RTX 4090 cards (49,140 MiB, 450 W power limit) of
one host machine. No rule reads them. For comparison, the steady seconds per iteration (checkpoints 500 to 7,000) of the
other three conditions' trainings at seeds 0 to 4 are 0.11634 to 0.11891 (tracking-only), 0.12241 to 0.12641
(single-network recovery) and 0.14474 to 0.15062 (single-network recovery with a wider decoder).

Table 1:

| Condition | Seed | Exit code | Last iteration | Finite | Seconds per iteration, checkpoints 500 to 7,000 | Seconds per iteration, last two logged rows | Card memory peak (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tracking-only with a wider decoder | 0 | 0 | 7000 | yes | 0.13926 | 0.13889 | 13520 |
| tracking-only with a wider decoder | 1 | 0 | 7000 | yes | 0.14042 | 0.14018 | 13520 |
| tracking-only with a wider decoder | 2 | 0 | 7000 | yes | 0.14278 | 0.14231 | 13520 |
| tracking-only with a wider decoder | 3 | 0 | 7000 | yes | 0.13932 | 0.13928 | 17994 |
| tracking-only with a wider decoder | 4 | 0 | 7000 | yes | 0.14030 | 0.14011 | 30254 |

**The three checks.** Table 2 gives, per training, check (a) (iteration 7,000 reached, every value finite), check (b)
(the stored arguments that differ from those of the MoE-actor study's tracking-only training of seed 2) and check (c)
(the actor's parameters, encoder plus decoder, against those of single-network recovery with a wider decoder at the same
seed, and the count over `pi_live`). The actor of the presets has 9,116,477 parameters (encoder 4,259,616, decoder
4,856,861). All five pass, and the outcomes were written down before the rollouts of each training were launched.

Table 2:

| Seed | (a) | (b) | Stored arguments that differ from tracking-only seed 2's | `dec_hidden` | (c) | Parameters, this training | Parameters, single-network recovery with a wider decoder, same seed | Count over `pi_live` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | passes | passes | dec_hidden, log_dir, seed | "3200,1600,800,400" | passes | 14,267,645 (4,259,616 + 10,008,029) | 14,267,645 | 14,267,645 |
| 1 | passes | passes | dec_hidden, log_dir, seed | "3200,1600,800,400" | passes | 14,267,645 (4,259,616 + 10,008,029) | 14,267,645 | 14,267,645 |
| 2 | passes | passes | dec_hidden, log_dir | "3200,1600,800,400" | passes | 14,267,645 (4,259,616 + 10,008,029) | 14,267,645 | 14,267,645 |
| 3 | passes | passes | dec_hidden, log_dir, seed | "3200,1600,800,400" | passes | 14,267,645 (4,259,616 + 10,008,029) | 14,267,645 | 14,267,645 |
| 4 | passes | passes | dec_hidden, log_dir, seed | "3200,1600,800,400" | passes | 14,267,645 (4,259,616 + 10,008,029) | 14,267,645 | 14,267,645 |

**Readings per training.** Table 3 gives every training's readings: this study's five and the three conditions they
are compared with. The tracking error over the 34 commanded clips is in metres, per set and as the mean of the three
sets of the last checkpoint; R, J (of the 100 placed starts) and F (of the 100 twins) per set; the commanded clips
completed (of 34) and the excluded clips completed (of 6) per set; the tracking error over the six excluded clips per
set; the tracking errors (one set each) at the checkpoints 1,000 and 500 iterations before the last; and the
supplementary value (the mean of the last checkpoint's value and those two). The values of the three other conditions
are those the MoE-actor study read. For single-network recovery, the rows are the MoE-actor study's training at each
seed.

Table 3:

| Condition | Seed | Tracking error per set (m) | Mean (m) | R per set | Mean R | J per set | F per set | Commanded clips completed per set (of 34) | Excluded clips completed per set (of 6) | Tracking error over the six excluded clips per set (m) | 1,000 before (m) | 500 before (m) | Supplementary value (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking-only with a wider decoder | 0 | 0.02606, 0.02606, 0.02606 | 0.02606 | 90, 92, 89 | 90.3 | 89, 89, 84 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03841, 0.03843, 0.03841 | 0.02693 | 0.02644 | 0.02648 |
| tracking-only | 0 | 0.02746, 0.02743, 0.02744 | 0.02744 | 95, 91, 92 | 92.7 | 94, 89, 90 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.04032, 0.04031, 0.04016 | 0.02822 | 0.02742 | 0.02769 |
| single-network recovery | 0 | 0.03424, 0.03422, 0.03408 | 0.03418 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 34, 34, 34 | 5, 5, 5 | 0.05446, 0.05413, 0.05418 | 0.03376 | 0.03398 | 0.03397 |
| single-network recovery with a wider decoder | 0 | 0.03169, 0.03168, 0.03171 | 0.03169 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 33, 33, 34 | 6, 6, 6 | 0.05134, 0.05124, 0.05123 | 0.03251 | 0.03278 | 0.03233 |
| tracking-only with a wider decoder | 1 | 0.02638, 0.02643, 0.02639 | 0.02640 | 90, 81, 88 | 86.3 | 88, 81, 81 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03762, 0.03764, 0.03761 | 0.02664 | 0.02642 | 0.02649 |
| tracking-only | 1 | 0.02709, 0.02745, 0.02743 | 0.02732 | 64, 69, 65 | 66.0 | 60, 64, 65 | 0, 0, 0 | 34, 33, 33 | 6, 6, 6 | 0.03921, 0.03920, 0.03919 | 0.02831 | 0.02770 | 0.02778 |
| single-network recovery | 1 | 0.03589, 0.03571, 0.03569 | 0.03576 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 32, 34, 34 | 6, 6, 5 | 0.05735, 0.05770, 0.05795 | 0.03656 | 0.03528 | 0.03587 |
| single-network recovery with a wider decoder | 1 | 0.03159, 0.03161, 0.03184 | 0.03168 | 97, 97, 97 | 97.0 | 96, 96, 96 | 0, 0, 0 | 34, 34, 33 | 6, 6, 6 | 0.05033, 0.05029, 0.05022 | 0.03237 | 0.03218 | 0.03208 |
| tracking-only with a wider decoder | 2 | 0.02707, 0.02700, 0.02698 | 0.02702 | 83, 90, 86 | 86.3 | 79, 86, 82 | 0, 0, 0 | 33, 34, 34 | 6, 6, 6 | 0.03853, 0.03866, 0.03868 | 0.02783 | 0.02726 | 0.02737 |
| tracking-only | 2 | 0.02713, 0.02716, 0.02719 | 0.02716 | 79, 76, 81 | 78.7 | 75, 73, 78 | 0, 0, 0 | 34, 34, 34 | 6, 6, 5 | 0.03890, 0.03886, 0.03921 | 0.02852 | 0.02789 | 0.02786 |
| single-network recovery | 2 | 0.03282, 0.03284, 0.03299 | 0.03288 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 34, 34 | 5, 6, 5 | 0.05416, 0.05328, 0.05385 | 0.03358 | 0.03339 | 0.03328 |
| single-network recovery with a wider decoder | 2 | 0.03160, 0.03161, 0.03164 | 0.03162 | 95, 95, 95 | 95.0 | 95, 95, 95 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.04997, 0.04990, 0.05004 | 0.03280 | 0.03222 | 0.03221 |
| tracking-only with a wider decoder | 3 | 0.02614, 0.02613, 0.02616 | 0.02614 | 82, 84, 86 | 84.0 | 79, 82, 81 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03768, 0.03778, 0.03783 | 0.02689 | 0.02660 | 0.02654 |
| tracking-only | 3 | 0.02762, 0.02765, 0.02763 | 0.02763 | 92, 94, 95 | 93.7 | 91, 94, 94 | 0, 0, 1 | 34, 34, 34 | 6, 5, 6 | 0.04086, 0.05634, 0.04067 | 0.02858 | 0.02789 | 0.02803 |
| single-network recovery | 3 | 0.03543, 0.03556, 0.03489 | 0.03529 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 1, 0 | 33, 32, 34 | 6, 6, 6 | 0.05628, 0.05619, 0.05585 | 0.03534 | 0.03481 | 0.03515 |
| single-network recovery with a wider decoder | 3 | 0.03331, 0.03334, 0.03335 | 0.03333 | 97, 97, 97 | 97.0 | 97, 97, 97 | 0, 0, 0 | 33, 34, 34 | 6, 6, 6 | 0.05229, 0.05227, 0.05243 | 0.03364 | 0.03291 | 0.03330 |
| tracking-only with a wider decoder | 4 | 0.02666, 0.02666, 0.02677 | 0.02670 | 77, 74, 78 | 76.3 | 73, 70, 74 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03753, 0.03756, 0.03757 | 0.02654 | 0.02632 | 0.02652 |
| tracking-only | 4 | 0.02712, 0.02718, 0.02710 | 0.02713 | 82, 85, 88 | 85.0 | 81, 83, 82 | 1, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03920, 0.03916, 0.03911 | 0.02749 | 0.02720 | 0.02727 |
| single-network recovery | 4 | 0.03215, 0.03221, 0.03212 | 0.03216 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 33, 34 | 5, 5, 5 | 0.05452, 0.05403, 0.05414 | 0.03258 | 0.03251 | 0.03242 |
| single-network recovery with a wider decoder | 4 | 0.03331, 0.03331, 0.03332 | 0.03331 | 96, 96, 96 | 96.0 | 95, 95, 95 | 0, 0, 0 | 33, 34, 34 | 6, 6, 6 | 0.05109, 0.05113, 0.05096 | 0.03508 | 0.03438 | 0.03426 |

**Outcome: the declared reading.** All five trainings reached iteration 7,000 and passed the three checks, so the rules
are read. Table 4 gives, per seed and as the mean over seeds 0 to 4, the tracking error of each of the four conditions at
the last checkpoint (the means of Table 3), g, the wider decoder's own tracking cost, the tracking cost of
single-network recovery and the reduction, in metres.

Table 4:

| Seed | tracking-only | tracking-only with a wider decoder | single-network recovery | single-network recovery with a wider decoder | g | the wider decoder's own tracking cost | tracking cost of single-network recovery | the reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02744 | 0.02606 | 0.03418 | 0.03169 | +0.00138 | +0.00563 | +0.00674 | +0.00111 |
| 1 | 0.02732 | 0.02640 | 0.03576 | 0.03168 | +0.00092 | +0.00528 | +0.00844 | +0.00316 |
| 2 | 0.02716 | 0.02702 | 0.03288 | 0.03162 | +0.00014 | +0.00460 | +0.00572 | +0.00112 |
| 3 | 0.02763 | 0.02614 | 0.03529 | 0.03333 | +0.00149 | +0.00719 | +0.00766 | +0.00047 |
| 4 | 0.02713 | 0.02670 | 0.03216 | 0.03331 | +0.00043 | +0.00661 | +0.00503 | -0.00158 |
| mean | 0.02734 | 0.02646 | 0.03405 | 0.03233 | +0.00087 | +0.00586 | +0.00672 | +0.00085 |

- **Rule on the tracking cost.** The mean of the reduction is +0.000854 m, positive at 4 seeds and negative at 1, and
  below 0.001 m: the rule reads "does not lower it".
- **Rule on the tracking error of tracking-only training.** The mean of g is +0.000874 m, positive at 5 seeds and
  negative at none, strictly between -0.001 m and 0.001 m: the rule reads "does not change it".
- **Answer.** The rule on the tracking cost reads "does not lower it", so the answer is no.
- **Qualification.** The rule on the tracking cost was declared before the five trainings but with three of its four
  inputs known (Declaration); its outcome is reported with that qualification. The mean of the reduction is 0.00015 m
  below the 0.001 m at which the rule would read "undecided", and the mean of g is 0.00013 m below the 0.001 m at
  which, with g positive at all five seeds, the rule on g would read "lowers it by less than 0.003 m".

**Description, written after the results were known, from declared quantities.** The 0.00173 m (0.001729 m before
rounding) is the mean over seeds 0 to 4 of the known part of the reduction (Declaration); with the five tracking errors
of tracking-only with a wider decoder it is the sum of the mean of g, 0.00087 m, and the mean of the reduction,
0.00085 m. About half of it is therefore also there in tracking-only training: tracking-only with a wider decoder has
the lower tracking error at each of the five seeds (g positive, +0.00014 to +0.00149 m). The wider decoder's own
tracking cost is positive at every seed (+0.00460 to +0.00719 m) and 0.87 of the tracking cost of single-network
recovery in the mean (0.00586 against 0.00672 m). The sign of the reduction differs between seeds on the declared, the
supplementary and the sensitivity reading. No cause is stated, and no standard error, test or other statistic that the
declaration did not declare was computed. What cannot be said from the outcome: that the wider decoder leaves the
tracking error of tracking-only training unchanged, or that it leaves the tracking cost unchanged. On the supplementary
reading (below) the mean of g, +0.001048 m, is above the 0.001 m at which its rule reads "lowers it by less than
0.003 m". The reduction holds the tracking errors of two recovery conditions; repeated trainings of single-network
recovery end up to 0.0031 m apart at one seed, and single-network recovery with a wider decoder has no repeat. These
trainings neither establish nor exclude a reduction of about 0.001 m.

**Without a rule: mean and standard deviation of the five tracking errors** (divisor n - 1; seeds 0 to 4).

| Condition | Mean (m) | Standard deviation (m) |
| --- | --- | --- |
| tracking-only with a wider decoder | 0.02646 | 0.00040 |
| tracking-only | 0.02734 | 0.00021 |

**Without a rule: R, J, F, the clips completed and the excluded clips** are in Table 3; no rule reads them. In the
five trainings, R is 90.3, 86.3, 86.3, 84.0 and 76.3 (mean of three sets) at seeds 0 to 4, against 92.7, 66.0, 78.7, 93.7
and 85.0 for tracking-only; F is 0 in every set of the five trainings; they complete the 34 commanded clips in every set
but one (33 in one set of seed 2) and the six excluded clips in every set.

**Exploratory: second reading (supplementary values).** The tracking errors are replaced by the supplementary values
(Table 3), in all four conditions. The columns are those of Table 4.

Table 5:

| Seed | tracking-only | tracking-only with a wider decoder | single-network recovery | single-network recovery with a wider decoder | g | the wider decoder's own tracking cost | tracking cost of single-network recovery | the reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02769 | 0.02648 | 0.03397 | 0.03233 | +0.00122 | +0.00585 | +0.00628 | +0.00043 |
| 1 | 0.02778 | 0.02649 | 0.03587 | 0.03208 | +0.00129 | +0.00559 | +0.00809 | +0.00250 |
| 2 | 0.02786 | 0.02737 | 0.03328 | 0.03221 | +0.00049 | +0.00484 | +0.00542 | +0.00059 |
| 3 | 0.02803 | 0.02654 | 0.03515 | 0.03330 | +0.00149 | +0.00675 | +0.00711 | +0.00036 |
| 4 | 0.02727 | 0.02652 | 0.03242 | 0.03426 | +0.00075 | +0.00774 | +0.00515 | -0.00259 |
| mean | 0.02773 | 0.02668 | 0.03414 | 0.03283 | +0.00105 | +0.00615 | +0.00641 | +0.00026 |

The rule on the tracking cost reads "does not lower it" (mean of the reduction +0.000257 m, positive at 4 seeds, negative
at 1). The rule on g reads "lowers it by less than 0.003 m" (mean of g +0.001048 m, positive at 5 seeds). The answer is
no.

**Exploratory: third reading (sensitivity).** The value of single-network recovery at a seed is replaced by the mean
over its trainings with identical arguments that have a reading from three sets of rollouts on RTX 3090 cards (four at
seeds 0 and 1, two at seeds 2 to 4; Declaration). The tracking error of single-network recovery in Table 6 is that
mean; the other three conditions' values are those of Table 4, so g is as in Table 4.

Table 6:

| Seed | tracking-only | tracking-only with a wider decoder | single-network recovery | single-network recovery with a wider decoder | g | the wider decoder's own tracking cost | tracking cost of single-network recovery | the reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02744 | 0.02606 | 0.03447 | 0.03169 | +0.00138 | +0.00563 | +0.00703 | +0.00140 |
| 1 | 0.02732 | 0.02640 | 0.03444 | 0.03168 | +0.00092 | +0.00528 | +0.00712 | +0.00184 |
| 2 | 0.02716 | 0.02702 | 0.03368 | 0.03162 | +0.00014 | +0.00460 | +0.00652 | +0.00192 |
| 3 | 0.02763 | 0.02614 | 0.03456 | 0.03333 | +0.00149 | +0.00719 | +0.00692 | -0.00027 |
| 4 | 0.02713 | 0.02670 | 0.03324 | 0.03331 | +0.00043 | +0.00661 | +0.00611 | -0.00051 |
| mean | 0.02734 | 0.02646 | 0.03408 | 0.03233 | +0.00087 | +0.00586 | +0.00674 | +0.00088 |

The rule on the tracking cost reads "does not lower it" (mean of the reduction +0.000876 m, positive at 3 seeds and
negative at 2). The rule on g reads "does not change it", as in the declared reading, since only single-network
recovery is replaced. The answer is no.

**What the results do not show.**

- **Cause.** The study does not say why the tracking error of tracking-only with a wider decoder is lower than that of
  tracking-only at each of the five seeds (g +0.00014 to +0.00149 m), nor why the wider decoder's own tracking cost is
  positive at every seed.
- **Small effects.** The mean of the reduction (0.00085 m) and the mean of g (0.00087 m) are each within 0.00015 m of a
  threshold; the reduction's sign differs between seeds on every reading; repeated trainings of single-network recovery
  end up to 0.0031 m apart at one seed, and single-network recovery with a wider decoder has no repeat. These
  trainings neither establish nor exclude a reduction of about 0.001 m.
- **Rollout code.** The readings of tracking-only and of single-network recovery at seeds 0 and 1 rest on rollouts
  made with another revision's code than the others; whether that changes a reading was not tested.
- **Simulation only.** The rollouts are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.
