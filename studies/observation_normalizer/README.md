# Statistics of the policy's observation normalizer from the tracking regime, in recovery training

**Question.** On BlinkMimic 2 a **control** is one 0.02 s policy step. A **recovery training** is a training with the
seven recovery options of `PRESET[recovery]` ([RECOVERY.md](../../RECOVERY.md)), in which each control has a
**regime**, that of the state it starts from: **recovery** while the robot recovers, **blend** during the return to the
command, **tracking** otherwise. The policy standardizes its observation with running statistics, a mean and a variance
per entry, which the trainer updates from the observation of every collected control, whatever its regime (all-regime
statistics). This study adds a trainer option, `--obs_norm_tracking_regime`, with which those statistics are updated
only from the observations of collected controls in the tracking regime, and asks: in single-network recovery at 7,000
iterations, is the tracking error lower when the policy's observation normalizer takes its statistics from the tracking
regime only, and does the policy keep getting up? The two conditions are single-network recovery and single-network
recovery with tracking-regime statistics. At one seed, d is the tracking error of single-network recovery minus that of
single-network recovery with tracking-regime statistics; a positive d is a lower tracking error with the option.

**Answer.**

- **Rules.** The tracking error rule reads "do not change it": the mean of d over seeds 0 to 4 is +0.00056 m, with d
  positive at 3 seeds and negative at 2 (+0.00164, -0.00071, +0.00058, -0.00062 and +0.00192 m), and the rule reads "do
  not change it" when the mean of d lies strictly between -0.001 m and 0.001 m. The getting-up rule reads "keeps getting
  up": R, the number of the 100 placed starts that get up, is 98.0 to 99.0 with tracking-regime statistics and 97.7 to
  99.0 without, and at no seed lower with the option. The answer to the question is no: the tracking error is not lower
  by 0.003 m or more, which the answer yes required (the rule reads "do not change it"; the mean of d is +0.00056 m).
- **The option takes effect.** All ten trainings reached iteration 7,000 without non-finite values. With the option, the
  count of observations in the trained policy's statistics divided by the collected controls is 0.700394 to 0.706262,
  and differs from the logged share of the tracking regime by at most 0.000002 at the six decimals of Table 2; without
  it, the quotient is 1.000000. The declared tolerance is 0.02.
- **What the option changed, and what it did not (description written after the results were known, without a rule).**
  With the option the trained policy's statistics are updated from tracking controls only (Table 2), and their standard
  deviation for the root orientation relative to the reference is 1.002 to 1.100 times that of the tracking-only
  training of the same seed (trained policy; 1.000 to 1.099 for the averaged policy), against 2.848 to 3.232 and 2.831
  to 3.214 without the option (Tables 3a and 3b). For this group the option brought the statistics to the scale of the
  tracking-only training's; for the gravity direction it did not (next item). If the tracking controls of a recovery
  training have the observations of a tracking-only training (the assumption the declaration states as untested), the
  policy with the option receives the root orientation, while the robot tracks, on about the scale of a tracking-only
  policy; the observations the policy receives were not read. The tracking error did not change by the declared rule
  ("do not change it"), and R stayed at 98 to 99.
- **Gravity direction (description written after the results were known, without a rule).** With the option, the
  relative standard deviation of the gravity direction is 0.833 to 0.871 (trained policy) and 0.832 to 0.870 (averaged
  policy), against 1.410 to 1.459 and 1.415 to 1.464 without it: below that of the tracking-only training, not at 1. The
  joint velocities (0.889 to 0.932) and the angular velocity (0.874 to 0.942) are also below 1 with the option, as they
  are without it (0.902 to 0.936 and 0.907 to 0.975; trained policy, Table 3a). This study does not establish a cause.
  It bears on an assumption the declaration stated as untested: that the tracking controls of a recovery training have
  the statistics of a tracking-only training.
- **Size of the differences between repeated trainings (description written after the results were known, with
  declared numbers only).** This study's trainings of single-network recovery repeat the MoE-actor study's trainings of
  single-network recovery with identical stored arguments (at seeds 2 to 4 the MoE-actor study's ran at a revision whose
  `src/` and `tools/` equal those of this branch's base, at seeds 0 and 1 at revision 8ad67d9d324c, whose differences
  the [learning-rate page's revisions table](../learning_rate_schedule/README.md#results) gives). This study's minus
  the MoE-actor study's tracking error is +0.00099, -0.00217, +0.00159, -0.00147 and +0.00215 m at seeds 0 to 4, while
  the largest |d| is 0.00192 m. No d reaches 0.003 m and the mean of d is +0.00056 m, so the declared rule does not
  read "lower it"; no statistic was declared that would exclude a true lowering of a given size. A lowering of about
  0.001 m is neither shown nor excluded: the differences between repeated trainings are 0.00099 to 0.00217 m in size.
- **Share of the tracking cost (without a rule).** The mean of d is 0.081 of the mean tracking cost of this study's
  single-network recovery trainings (0.00693 m), each cost being that training's tracking error minus the tracking error
  of the MoE-actor study's tracking-only training at the same seed. For this mean of d the tracking error rule reads "do
  not change it".
- **Second and third readings (exploratory).** The tracking error rule reads "do not change it" on the supplementary
  reading (mean of d +0.00024 m, d positive at 3 seeds) and on the sensitivity reading (+0.00037 m, positive at 4
  seeds), and the answer is no on both. On the sensitivity reading the getting-up rule was read again and reads "keeps
  getting up". On the supplementary reading the rules program did not read the getting-up rule again and used the
  reading of the last checkpoint; the getting-up rule read on R at the last three checkpoints, added after every value
  was known and after an independent check asked for it, also reads "keeps getting up". The sensitivity reading without
  the pair study's trainings (mean of d +0.00029 m, positive at 3 seeds; not declared, computed after every value was
  known, and not documented as chosen before the values were known) gives the same readings.

This study trains BlinkMimic 2 with `python -m blinkmimic2.train`, rolls out the checkpoints with `tools/rollouts.py` on
the scene of the pair study, reads the rollouts with `studies/recovery_pair/readings.py` and
`studies/recovery_pair/groups.py`, and applies the declared rules with a program that is not part of this repository
(the rules program); Tables 4 and 5 hold the per-seed values it reads. The page continues the [study of a learning rate
that decays within the training](../learning_rate_schedule/README.md) and the [study of StableMimic's mixture-of-experts
(MoE) actor](../moe_actor/README.md). It uses the condition names of the MoE-actor page for tracking-only (the recipe
without recovery training) and single-network recovery (recovery training with the trainer's one actor network,
`PRESET[recovery]`), trains with the presets' own learning-rate schedule (the constant schedule of the learning-rate
page), and reads the MoE-actor study's trainings of both conditions at seeds 0 to 4 at 7,000 iterations and, for the
sensitivity reading, the pair study's and the world-model study's trainings of single-network recovery at seeds 0 and 1
(the world-model study, in a separate pull request of this repository). As on those pages, a **command** is the 0.02 s
frame of the motion library that the policy reads; R counts the 100 placed starts (trials that start with the robot
placed at a low row of a get-up clip) that get up, J those that rejoin their command, F the 100 twins with a counted
fall, and E is the aligned body-position error in metres. The **tracking error** is the tracking error over the 34
commanded clips: the mean of E over the 34 clips that recovery training uses as commands, in the first-row trials of
those clips. The **clips completed** are the commanded clips (of 34) whose first-row trial reaches the clip's end. The
**tracking cost** of single-network recovery is its tracking error minus that of tracking-only at the same seed and
training length.

**Why the study was made.** In the MoE-actor study's five trainings of single-network recovery at 7,000 iterations, the
standard deviation of the policy's observation statistics, relative to the tracking-only training of the same seed, is
2.851 to 3.239 for the six entries of the root orientation relative to the reference, 1.432 to 1.464 for the three
entries of the gravity direction, and 0.899 to 1.095 for the other four groups of entries (trained policy; Table 3a of
this page, rows of the MoE-actor study's trainings). A policy trained with recovery therefore divides these two groups
by a larger standard deviation than a tracking-only policy does. If the tracking controls of a recovery training have
the observations of a tracking-only training (an assumption the declaration states as untested), the policy receives
these two groups, while the robot tracks, on a smaller scale than a tracking-only policy does. On the learning-rate
page, the rule on training length reads "is not" for the tracking cost of single-network recovery, and the decaying
schedule at 7,000 iterations "does not lower it", each with the caveat on kinds of card given there. This study tests
whether taking the policy's observation statistics from tracking controls only, which changes the statistics of every
group and most of all those of these two, lowers the tracking error.

## Declaration

### Conditions

A control's regime is that of the state it starts from ([RECOVERY.md](../../RECOVERY.md), "Order inside a control"):
**recovery** while the robot recovers, **blend** during the return to the command, **tracking** otherwise.

- **Single-network recovery** (all-regime statistics): `PRESET[recovery]` of
  [`scripts/presets.sh`](../../scripts/presets.sh) with `--ckpt_every 500`, as in the MoE-actor study. The statistics
  of the policy's observation normalizer (`pi.obs_norm`) are updated from the observation of every collected control.
- **Single-network recovery with tracking-regime statistics**: the same, plus `--obs_norm_tracking_regime`. The
  statistics of `pi.obs_norm`, and their count, are updated only from the observations of collected controls whose
  regime is tracking: the regime of the state the observation is taken from, control by control, the same regime that
  the log column `recovery_collected_share_tracking` counts. Observations of recovery and blend controls do not enter; a
  collection step with no tracking control leaves the statistics as they are. Nothing else differs: the policy's goal
  normalizer (`pi.goal_norm`), the critic's normalizer and the world model's three normalizers are updated from every
  collected control as before; the normalized observation is not clamped; the averaged policy's statistics remain the
  exponential moving average of the trained policy's, as before. [RECOVERY.md](../../RECOVERY.md), "Observation
  normalizer from the tracking regime (`--obs_norm_tracking_regime`)", describes the option.

The option is off by default. Without it the trainer runs the statements it ran before, and `args.json` holds no key for
it; with it `args.json` holds `"obs_norm_tracking_regime": true`. The trainer refuses the option without the recovery
options, since without them every control is in the tracking regime. The option is in `src/blinkmimic2/train.py` (the
option and the one call that selects the rows), `src/blinkmimic2/networks.py` (`RunningNorm.update_selected`, the update
from selected rows with tensors of fixed shape, so the collection step, which the trainer records as a CUDA graph on a
GPU and replays, keeps working) and `src/blinkmimic2/recovery.py` (`tracking`, whether a regime is tracking).
`python -m unittest discover -s tests` on the CPU passes 134 tests at the commit that adds the option, 2c6bdaba13dc:
the 124 of the base and the 10 of `tests/test_obs_norm.py`, which test the update from selected rows, the rows the
trainer's collection step selects, and the option's refusal and `args.json` key.

The trained policy is `pi_live` in a checkpoint, the weights the optimizer updates; the averaged policy is `pi`, their
exponential moving average, which the rollouts use.

| Condition | What it changes, against which preset | Length | Seeds | Trained in this study, or read from |
| --- | --- | --- | --- | --- |
| single-network recovery | `PRESET[recovery]` | 7,000 | 0 to 4 | this study (5) |
| single-network recovery with tracking-regime statistics | `PRESET[recovery]` plus `--obs_norm_tracking_regime` | 7,000 | 0 to 4 | this study (5) |
| tracking-only | `PRESET[recovery_control]` | 7,000 | 0 to 4 | the MoE-actor study's tracking-only (5), for the tracking cost |
| single-network recovery | `PRESET[recovery]` | 7,000 | 0 to 4; 0 and 1 | the MoE-actor study's single-network recovery (5); at seeds 0 and 1 also the pair study's and the world-model study's (2 each) |

The declared ten trainings are those of the first two rows, at one code revision, each on one RTX 4090 with 48 GB, the
kind of card of the MoE-actor study's trainings at 7,000 iterations; a training waits for such a card rather than move
to another kind. The declaration has the two trainings of a seed launched together, the condition launched first
alternating from seed to seed (single-network recovery first at seeds 0, 2 and 4); the ten were submitted one after
another in that order, with queueing allowed, and each started when a card was free (Changes to the declaration). The
code of this branch's base, the learning-rate study's branch, has `src/` and `tools/` identical file by file to
revision 806f97fbea35, from which the MoE-actor study's trainings at seeds 2 to 4 ran, so this study's single-network
recovery trainings are repeats of the MoE-actor study's with identical stored arguments (at seeds 0 and 1 the MoE-actor
study's trainings ran at revision 8ad67d9d324c, whose differences the learning-rate page's revisions table gives). The
declaration states this and trains both conditions anew. The trainings of the last row enter the sensitivity reading
and the per-seed comparison, and no declared rule; the pair study's store a checkpoint every 100 iterations instead of
500, and count as trainings with identical arguments here as on the MoE-actor page.

### Readings

The [MoE-actor study page](../moe_actor/README.md#readings) and the [pair-study page](../recovery_pair/README.md)
define R, J, F, C, E, the tracking error over the 34 commanded clips, the excluded clips, the ends per get-up window,
the sensitivity reading and the supplementary value. As in the learning-rate study, the tracking error of a training is
read at its last checkpoint as the mean of three sets of first-row rollouts, R as the mean of its three sets (chosen
where the declaration leaves open which sets R is read from), and the supplementary value from one set at each of the
checkpoints 500 and 1,000 iterations before the last. This page adds:

- **d.** At one seed, the tracking error of single-network recovery minus that of single-network recovery with
  tracking-regime statistics, both trained in this study, in metres. Both conditions have the same tracking-only
  training at a seed, so d is also the difference of their tracking costs.
- **Quotient.** For one training, the count of observations in the statistics of the trained policy's observation
  normalizer at the last checkpoint, divided by the number of collected controls (the value `sim_steps` stored in that
  checkpoint).
- **Logged share of the tracking regime.** The log column `recovery_collected_share_tracking`, one row per 100
  iterations, averaged over the rows with each row weighted by its number of collected controls; the first row also
  holds the 64 collection steps before the first iteration.
- **Relative standard deviation of a group of observation entries.** Per entry s = sqrt(var + 0.01^2), var being the
  normalizer's variance at the last checkpoint; per group the geometric mean of s over its entries; the value is that
  geometric mean for the training divided by the one for the tracking-only training of the same seed (the MoE-actor
  study's), the trained policy against the trained policy and the averaged policy against the averaged policy. The six
  groups are the joint positions, the joint velocities, the angular velocity, the gravity direction (three entries),
  the previous action and the root orientation relative to the reference (six entries).
- **Sensitivity reading, here.** The value of single-network recovery at a seed (its tracking error, and its R for the
  getting-up rule) is replaced by the mean over this study's training and the trainings of single-network recovery of
  the last row of the table above at that seed: four trainings at seeds 0 and 1, two at seeds 2 to 4. Single-network
  recovery with tracking-regime statistics keeps its one training.

### Decision rules

The declaration was written before the option's code was written and before any of this study's trainings was
started; the parts added to it later, before anything was launched or after the check run, are listed under Changes to
the declaration. Its check run, its check that the option takes effect, its rules and what it reports without a rule
are quoted below, in its order. References to the declaration's numbered items and the words "new" and "existing" are
replaced by words in brackets, and one reference to a numbered item is left out, marked [...].

> **Check run before the ten trainings.** One training with the option, seed 0, 200 iterations, on any free RTX 4090.
> It is read for three things only: that it ends without non-finite values, that the option takes effect (next
> paragraph), and the seconds per iteration. It is not rolled out and no outcome is read from it.
>
> **Check that the option takes effect**, made on the check run and on each of the five trainings with the option. The
> trainer logs, per 100 iterations, the share of collected controls in each regime. The count of observations in the
> statistics of the trained policy at the last checkpoint, divided by the number of collected controls, has to agree
> with the mean logged share of the tracking regime to within 0.02, the mean weighting each logged row by its number
> of collected controls (the first row also holds the 64 collection steps before the first iteration). The count is
> read from the trained policy, not from the averaged one, whose count is an average over iterations. For the five
> trainings without the option the same quotient has to be 1 to within 0.02. A training that fails this check is not
> read, and the cause is reported. Reported beside it for all ten trainings: the standard deviations of the six groups
> of entries relative to the tracking-only training of the same seed, as in [a reading, made before this study and
> without training, of the statistics of the MoE-actor study's trainings, computed as defined under Readings].
>
> **Rules.** With d the tracking error of single-network recovery minus that of single-network recovery with
> tracking-regime statistics at one seed, both trained under [this declaration], over seeds 0 to 4. Both conditions
> have the same tracking-only training at a seed, so d is also the difference of their tracking costs.
>
> - *Tracking error.* Tracking-regime statistics "lower it" if the mean of d is 0.003 m or more and d is positive at
>   four or five seeds. They "lower it by less than 0.003 m" if the mean of d is at least 0.001 m and below 0.003 m
>   and d is positive at all five seeds. They "raise it" if the mean of d is -0.003 m or less and d is negative at
>   four or five seeds, and "raise it by less than 0.003 m" if the mean of d is above -0.003 m and at most -0.001 m
>   and d is negative at all five seeds. They "do not change it" if the mean of d lies strictly between -0.001 m and
>   0.001 m. Otherwise the reading is "undecided".
> - *Getting up.* Single-network recovery with tracking-regime statistics "keeps getting up" if at every seed its R is
>   at least the R of single-network recovery minus 5, and "does not keep getting up" otherwise.
> - *Answer to [the question].* Yes if tracking-regime statistics lower the tracking error (0.003 m or more) and the
>   policy keeps getting up. If they lower it and the policy does not keep getting up, both readings are reported and
>   the answer is no. In every other case the answer is no, with the rule's reading.
> - *Trainings that do not end.* A training that ends on non-finite values is reported and not replaced, and for the
>   condition with tracking-regime statistics it is reported as a result of that condition. The rules are read only if
>   all ten trainings reach iteration 7,000 and pass the check above; otherwise no rule is read and the values of the
>   remaining seeds are reported without a rule.
>
> **Reported without a rule.** The mean of d as a share of the mean tracking cost of [this study's] single-network
> recovery trainings, each cost taken against the [MoE-actor study's] tracking-only training of the same seed [...]; per
> seed, the tracking error of [this study's] single-network recovery training beside that of [the MoE-actor study's] one
> with identical arguments; J, F, the clips completed and the six excluded clips; each rule read a second time on the
> supplementary reading, and a third time with the value of single-network recovery at a seed replaced by the mean over
> [this study's] and the [MoE-actor, pair and world-model studies'] trainings with identical arguments (the sensitivity
> reading [of the MoE-actor study page]). The second and third readings are exploratory.

Beside the declared comparison with the MoE-actor study's training, Table 7 also gives the pair study's and the
world-model study's trainings of single-network recovery at seeds 0 and 1.

The declaration also stated what was known beforehand about single-network recovery with tracking-regime statistics. The
entries of the two groups are entries of unit vectors, so a normalized entry is bounded; with the statistics of
tracking-only training the bound is larger than with those of single-network recovery, and it is reached by one entry at
a time, at a half turn of the root against the reference or with the robot upside down. An estimate, made with the
declaration, of where controls outside the tracking regime lie in the tracking-only statistics treated the statistics of
single-network recovery as a mixture of tracking controls and other controls, and assumed that the tracking controls of
a recovery training have the statistics of a tracking-only training. The declaration states that this assumption is not
tested (a qualification added before anything was launched; Changes to the declaration). If the estimate holds, large
normalized observations are the ordinary case while the robot recovers. The second rule reads getting up; the size of
the normalized observations outside the tracking regime was not read in these trainings. Not ordered by the
declaration, among other items: a clamp on the normalized observations, separate statistics per regime, a weighting of
the policy's loss by regime, and further seeds.

**Changes to the declaration, and what happened beside it.**

- **Qualifications of the estimate (added before anything was launched).** After an independent recomputation of the
  estimate, the declaration added that the assumption about the tracking controls of a recovery training is not
  tested, that for a few entries of the joint positions and velocities the estimate returns a negative variance at some
  seeds, and that the estimate moves with the logged share of the tracking regime it is weighted by.
- **Three unit tests added after a code review (before anything was launched).** A review of the option's code found
  that no test ran the trainer's own collection step, and that the check that the option takes effect cannot tell a
  selection by the regime of the state the observation is taken from apart from a selection by the regime one control
  later, which, by the declaration's estimate, would move the quotient by about 0.003 over 7,000 iterations, within the
  tolerance of 0.02. Three tests were added to `tests/test_obs_norm.py` that run `_collect_core`, the collection step
  taken from `train.py`'s source, on stand-ins on the CPU: one fails when the update is moved after the simulator step
  or after the episode ends, one checks that such a moved update selects other rows than those the log counts as
  tracking, and one checks that without the option every row enters. These tests, and not the check, establish which
  control's regime is read. The trainings ran from the commit that holds them, 2c6bdaba13dc.
- **Speed checks added after the check run (before the ten trainings).** The check run (seed 0, 200 iterations, with the
  option, on an RTX 4090 with 48 GB) ended without non-finite values, and its quotient, 0.201634, equals its logged
  share of the tracking regime, 0.201634 (the tracking regime is that small in the first 200 iterations of a recovery
  training). It took 0.72 s per iteration between iterations 100 and 200, against 0.12 s in the MoE-actor study's
  trainings, and its card drew about 115 W where theirs drew about 345 W. Two runs of 200 iterations at seed 0 were then
  made together, one without the option and one with it, read for seconds per iteration only: 0.122 s without the
  option, on the card of the check run, and 0.125 s with it, on another card of the same host machine, both cards
  drawing about 325 W. The power draws and the cards of these three runs were noted in the declaration when the runs
  were read; the runs' own files do not record them. The option is therefore not the cause of the check run's 0.72 s per
  iteration; what slowed the check run is not established. The three speeds are the difference of the logged wall-clock
  time between the rows of iterations 100 and 200 of each run's training log, divided by 100. Nothing else was read from
  these runs and none was rolled out.
- **How the ten trainings started.** They were submitted one after another in the declared order, with queueing
  allowed, and each started when a card was free. Each training's device was read once while it ran, for one training
  (single-network recovery, seed 4) about 20 minutes after it started.
- **Sets per checkpoint.** The last checkpoint (7,000) has three sets of rollouts and the checkpoints 6,000 and 6,500
  have one set each, as the supplementary value is defined and as in the learning-rate study.
- **Getting-up rule on the supplementary reading (after every value was known).** The declaration says each rule is
  read a second time on the supplementary reading. The supplementary value is defined for the tracking error only, so
  the rules program, as in the learning-rate study, read the tracking error rule a second time and gave the answer of
  that reading with the getting-up reading of the last checkpoint. After every value was known, and after an
  independent check of the results asked for it, the getting-up rule was also read on R at the three checkpoints (each
  alone, and on their mean, formed for R by analogy with the supplementary value). This reading is exploratory and is
  not made by the rules program; it applies the rules program's own functions unchanged.
- **Sensitivity reading without the pair study's trainings (not declared).** Given beside the declared sensitivity
  reading, because the pair study's trainings differ in the checkpoint interval; exploratory, computed outside the
  rules program after every value was known. It is not documented whether it was chosen before the values were known.

The rules program, with its 22 tests over every outcome, a missing training, a failed check, a non-finite training and
a missing reading, was finished before any rollout of the ten trainings existed.

## Commands, in order

Run from the repository root, in this repository's environment. `RUNS`, `STUDY`, `OUT`, `DIR`, `NAME`, `S`, `SCENE`,
`NABLAMIMIC`, `READER` and the revision variables are those of [the MoE-actor study
page](../moe_actor/README.md#commands-in-order); `BONES_LIB` is the pair study's `--bones_lib` string. NablaMimic, the
[fork](https://github.com/LingzheZhao/NablaMimic) that trains through a differentiable physics simulator, is a
repository separate from this one. After the first line, `...` stands for the common options `--log_dir $RUNS/NAME
--seed $S --bones_list= --motion_dir $DIR --bones_lib $BONES_LIB`.

1. **Check run**, seed 0, on one RTX 4090:

   ```bash
   source scripts/presets.sh
   python -m blinkmimic2.train --log_dir $RUNS/NAME --seed 0 --bones_list= --motion_dir $DIR \
       --bones_lib $BONES_LIB ${PRESET[recovery]} --ckpt_every 500 --obs_norm_tracking_regime --iterations 200
   ```

2. **Speed checks**, seed 0, launched together on two RTX 4090 cards with 48 GB:

   ```bash
   python -m blinkmimic2.train ... ${PRESET[recovery]} --ckpt_every 500 --iterations 200   # without the option
   python -m blinkmimic2.train ... ${PRESET[recovery]} --ckpt_every 500 --obs_norm_tracking_regime --iterations 200
   ```

3. **Trainings**, each on one RTX 4090 with 48 GB, seeds 0 to 4, submitted one after another seed by seed, with
   queueing allowed (single-network recovery first at seeds 0, 2 and 4, the other condition first at seeds 1 and 3):

   ```bash
   python -m blinkmimic2.train ... ${PRESET[recovery]} --ckpt_every 500   # single-network recovery
   python -m blinkmimic2.train ... ${PRESET[recovery]} --ckpt_every 500 \
       --obs_norm_tracking_regime   # single-network recovery with tracking-regime statistics
   ```

4. **Check that the option takes effect**, on the CPU, by a program that is not part of this repository: from each
   training's last checkpoint, `last.pt` in its `--log_dir`, the count of `pi_live`'s `obs_norm`, the number of
   collected controls `sim_steps` and the variances of `pi_live` and `pi`; from `train_log.csv` in the same folder the
   columns `sim_steps` and `recovery_collected_share_tracking`; and from `args.json` in the same folder the option; the
   tracking-only variances from the MoE-actor study's checkpoints at 7,000 iterations. Tables 2, 3a and 3b hold its
   values.
5. **Rollouts**, as step 2 of the MoE-actor study page, unchanged, with `tools/rollouts.py` of this branch's code
   revision 2c6bdaba13dc (the revision that trained the checkpoints), on one 24 GB RTX 3090 per batch: three sets at
   the last checkpoint (7000) and one set at each of the checkpoints 6000 and 6500.
6. **Readings**, as step 3 of that page, unchanged, on the CPU, with `READER` at 33125c24b8e6 and `NABLAMIMIC` at
   369a2833050b.
7. **Rules**, as step 4 of that page, from the values of Tables 4 and 5.

## What the study does not show

- **One host machine, separate devices.** All ten trainings ran on one host machine and one kind of card (RTX 4090,
  49,140 MiB, 450 W power limit), but the two conditions never shared a device of that host: single-network recovery
  ran on devices 0, 5 and 6, single-network recovery with tracking-regime statistics on devices 1, 2 and 4 (Table 1).
  Each training's device was read once while it ran, for one training about 20 minutes after it started.
- **Few trainings.** One training per condition and seed, five seeds. This study's single-network recovery trainings,
  repeats with identical arguments of the MoE-actor study's trainings (which at seeds 0 and 1 ran at revision
  8ad67d9d324c), differ from them by -0.00217 to +0.00215 m at one seed.
- **One length.** 7,000 iterations only.
- **One form of the option.** No clamp on the normalized observations, no separate statistics per regime; the policy's
  goal normalizer, the critic's normalizer and the world model's normalizers are unchanged.
- **Which control's regime is read.** The check that the option takes effect cannot tell a selection by the regime of
  the state the observation is taken from apart from a selection by the regime one control later; the three unit tests
  that run the trainer's collection step establish that (Changes to the declaration).
- **The independent check.** An independent check recomputed the tables from the per-clip reading files of each set, the
  option-check files and the training logs, and agreed with every value and rule reading. It raised five points: one
  led to the getting-up rule read on the three checkpoints (Results), three to additions that change no value or rule
  reading, and one to no change. It did not recompute the errors from the raw rollouts, did not load the checkpoints
  (their finiteness is taken from the files of the check that the option takes effect), did not run the tests of the
  rules program, and did not read the option's source, which was reviewed before the trainings.
- **Simulation only.** The readings are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.

## Results

**Revisions and cards.** The last column says, from a diff restricted to the code that the trainings, rollouts and
readings of each revision execute, how each differs from this branch's code. The last row is a revision of NablaMimic.

| Revision that ran | What it trained, computed or read | How its code differs from this branch's, in the code those commands execute |
| --- | --- | --- |
| 2c6bdaba13dc | The ten trainings of this study, the check run and the two speed checks; `tools/rollouts.py` for the rollouts of the ten trainings | none: this branch's commit that adds the option; the commit that adds this page changes no code |
| 806f97fbea35 | The MoE-actor study's trainings of tracking-only and single-network recovery at seeds 2 to 4, and their rollouts | `src/` and `tools/` are those of this branch's base file by file; this branch adds the option in `train.py`, `networks.py` and `recovery.py` of `src/blinkmimic2`, which `tools/` does not call; without the option the same statements run |
| 8ad67d9d324c, f29424a6666c, e692ba9baac8 | The MoE-actor study's trainings at seeds 0 and 1, the pair study's and the world-model study's trainings of single-network recovery, and their rollouts | as the [learning-rate page's revisions table](../learning_rate_schedule/README.md#results) gives; in addition, none of them has the option, which these trainings did not pass |
| 33125c24b8e6 | `readings.py` and `groups.py` for every reading of this study's trainings; the readings of the comparison trainings are those the learning-rate study read, at the revisions its table gives | `readings.py` is this branch's; `groups.py` differs from this branch's only in its module docstring, and `pair.json` in one sentence of the text that defines E; no change of behaviour |
| 369a2833050b | NablaMimic's `studies/recovery/readings_core.py`, which `readings.py` calls at every reading | none, as on the learning-rate page |

The ten trainings, their rollouts and their readings ran: each training exited with code 0 at iteration 7,000, every
floating tensor of its last checkpoint and every logged value is finite, and the last logged row counts no non-finite
update. All 20 batches of rollouts ended with every rollout made, and all 30 readings (three checkpoints per training)
ended with return code 0. The rollouts ran on RTX 3090 cards with 24,576 MiB at a 350 W power limit, on the pair study's
scene used as it is. The stored arguments of the two trainings of a seed differ only in `obs_norm_tracking_regime`, and
those of one condition differ between seeds only in the seed and the output folder.

Table 1 gives each training's device on the one host machine (RTX 4090, 49,140 MiB, 450 W power limit), its seconds per
iteration and its card memory peak. Seconds per iteration are given two ways: the difference of the file times of the
checkpoints at 7,000 and 500 iterations divided by 6,500, and the trainer's logged wall-clock time between the last two
logged rows divided by their 100 iterations. No rule reads them, and with the two conditions on different devices they
are not read as a cost of the option.

| Condition | Seed | Exit code | Last iteration | Finite | Device | Seconds per iteration, checkpoints 500 to 7,000 | Seconds per iteration, last two logged rows | Card memory peak (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single-network recovery | 0 | 0 | 7000 | yes | 6 | 0.12238 | 0.12218 | 12668 |
| single-network recovery with tracking-regime statistics | 0 | 0 | 7000 | yes | 1 | 0.12465 | 0.12420 | 12670 |
| single-network recovery | 1 | 0 | 7000 | yes | 0 | 0.12220 | 0.12222 | 18546 |
| single-network recovery with tracking-regime statistics | 1 | 0 | 7000 | yes | 2 | 0.12642 | 0.12618 | 12670 |
| single-network recovery | 2 | 0 | 7000 | yes | 6 | 0.12230 | 0.12215 | 23266 |
| single-network recovery with tracking-regime statistics | 2 | 0 | 7000 | yes | 1 | 0.12460 | 0.12424 | 24854 |
| single-network recovery | 3 | 0 | 7000 | yes | 5 | 0.12239 | 0.12211 | 12670 |
| single-network recovery with tracking-regime statistics | 3 | 0 | 7000 | yes | 2 | 0.12640 | 0.12611 | 12670 |
| single-network recovery | 4 | 0 | 7000 | yes | 0 | 0.12218 | 0.12193 | 12670 |
| single-network recovery with tracking-regime statistics | 4 | 0 | 7000 | yes | 4 | 0.12376 | 0.12380 | 15822 |

**Check that the option takes effect.** Table 2 gives, per training, whether the option is in the stored arguments,
the count of observations in the trained policy's statistics at iteration 7,000, the collected controls, the quotient,
its expected value (the logged share of the tracking regime, weighted as declared, with the option; 1 without it), the
difference and whether it passes (|quotient - expected value| <= 0.02, and the option in the stored arguments exactly
for the condition with tracking-regime statistics). All ten pass.

| Condition | Seed | Option in arguments | Count, trained policy | Collected controls | Quotient | Expected value | Difference | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single-network recovery | 0 | False | 71942144 | 71942144 | 1.000000 | 1.000000 | +0.000000 | yes |
| single-network recovery with tracking-regime statistics | 0 | True | 50450932 | 71942144 | 0.701271 | 0.701271 | +0.000000 | yes |
| single-network recovery | 1 | False | 71942144 | 71942144 | 1.000000 | 1.000000 | +0.000000 | yes |
| single-network recovery with tracking-regime statistics | 1 | True | 50387852 | 71942144 | 0.700394 | 0.700392 | +0.000002 | yes |
| single-network recovery | 2 | False | 71942144 | 71942144 | 1.000000 | 1.000000 | +0.000000 | yes |
| single-network recovery with tracking-regime statistics | 2 | True | 50428608 | 71942144 | 0.700961 | 0.700960 | +0.000000 | yes |
| single-network recovery | 3 | False | 71942144 | 71942144 | 1.000000 | 1.000000 | +0.000000 | yes |
| single-network recovery with tracking-regime statistics | 3 | True | 50508808 | 71942144 | 0.702075 | 0.702075 | +0.000000 | yes |
| single-network recovery | 4 | False | 71942144 | 71942144 | 1.000000 | 1.000000 | +0.000000 | yes |
| single-network recovery with tracking-regime statistics | 4 | True | 50809976 | 71942144 | 0.706262 | 0.706262 | +0.000000 | yes |

**Group statistics (reported beside the check, without a rule).** Table 3 gives the relative standard deviation of the
six groups of observation entries at iteration 7,000, for the trained policy and for the averaged policy, for this
study's ten trainings and, for reference, for the MoE-actor study's five trainings of single-network recovery.

Table 3a, trained policy (`pi_live`):

| Training | joint positions | joint velocities | angular velocity | gravity direction | previous action | root orientation relative to the reference |
| --- | --- | --- | --- | --- | --- | --- |
| single-network recovery, seed 0 | 1.071 | 0.920 | 0.975 | 1.459 | 1.044 | 3.144 |
| single-network recovery, seed 1 | 1.088 | 0.936 | 0.958 | 1.442 | 1.059 | 3.102 |
| single-network recovery, seed 2 | 1.064 | 0.909 | 0.928 | 1.410 | 1.040 | 2.848 |
| single-network recovery, seed 3 | 1.062 | 0.902 | 0.907 | 1.421 | 1.033 | 3.069 |
| single-network recovery, seed 4 | 1.058 | 0.934 | 0.951 | 1.427 | 1.033 | 3.232 |
| single-network recovery with tracking-regime statistics, seed 0 | 0.998 | 0.932 | 0.942 | 0.871 | 0.996 | 1.059 |
| single-network recovery with tracking-regime statistics, seed 1 | 0.996 | 0.927 | 0.937 | 0.846 | 1.002 | 1.041 |
| single-network recovery with tracking-regime statistics, seed 2 | 0.977 | 0.908 | 0.912 | 0.847 | 0.981 | 1.002 |
| single-network recovery with tracking-regime statistics, seed 3 | 1.001 | 0.889 | 0.874 | 0.835 | 0.993 | 1.058 |
| single-network recovery with tracking-regime statistics, seed 4 | 0.983 | 0.917 | 0.911 | 0.833 | 0.983 | 1.100 |
| single-network recovery, the MoE-actor study's training, seed 0 | 1.083 | 0.917 | 0.963 | 1.464 | 1.047 | 3.164 |
| single-network recovery, the MoE-actor study's training, seed 1 | 1.095 | 0.934 | 0.955 | 1.442 | 1.066 | 3.086 |
| single-network recovery, the MoE-actor study's training, seed 2 | 1.060 | 0.899 | 0.919 | 1.432 | 1.038 | 2.851 |
| single-network recovery, the MoE-actor study's training, seed 3 | 1.080 | 0.922 | 0.947 | 1.445 | 1.046 | 3.122 |
| single-network recovery, the MoE-actor study's training, seed 4 | 1.061 | 0.925 | 0.949 | 1.437 | 1.035 | 3.239 |

Table 3b, averaged policy (`pi`):

| Training | joint positions | joint velocities | angular velocity | gravity direction | previous action | root orientation relative to the reference |
| --- | --- | --- | --- | --- | --- | --- |
| single-network recovery, seed 0 | 1.069 | 0.918 | 0.973 | 1.464 | 1.043 | 3.127 |
| single-network recovery, seed 1 | 1.087 | 0.936 | 0.957 | 1.444 | 1.059 | 3.082 |
| single-network recovery, seed 2 | 1.063 | 0.910 | 0.929 | 1.415 | 1.039 | 2.831 |
| single-network recovery, seed 3 | 1.062 | 0.901 | 0.905 | 1.426 | 1.032 | 3.053 |
| single-network recovery, seed 4 | 1.058 | 0.936 | 0.954 | 1.435 | 1.032 | 3.214 |
| single-network recovery with tracking-regime statistics, seed 0 | 0.996 | 0.931 | 0.940 | 0.870 | 0.994 | 1.058 |
| single-network recovery with tracking-regime statistics, seed 1 | 0.993 | 0.926 | 0.937 | 0.844 | 1.000 | 1.039 |
| single-network recovery with tracking-regime statistics, seed 2 | 0.975 | 0.908 | 0.913 | 0.845 | 0.980 | 1.000 |
| single-network recovery with tracking-regime statistics, seed 3 | 0.999 | 0.888 | 0.872 | 0.834 | 0.992 | 1.057 |
| single-network recovery with tracking-regime statistics, seed 4 | 0.982 | 0.919 | 0.914 | 0.832 | 0.983 | 1.099 |
| single-network recovery, the MoE-actor study's training, seed 0 | 1.082 | 0.915 | 0.961 | 1.470 | 1.046 | 3.147 |
| single-network recovery, the MoE-actor study's training, seed 1 | 1.094 | 0.934 | 0.953 | 1.443 | 1.065 | 3.067 |
| single-network recovery, the MoE-actor study's training, seed 2 | 1.059 | 0.900 | 0.920 | 1.437 | 1.038 | 2.834 |
| single-network recovery, the MoE-actor study's training, seed 3 | 1.079 | 0.922 | 0.947 | 1.451 | 1.045 | 3.106 |
| single-network recovery, the MoE-actor study's training, seed 4 | 1.061 | 0.927 | 0.952 | 1.444 | 1.035 | 3.221 |

Range over the five seeds of this study's trainings, smallest to largest: root orientation relative to the reference,
single-network recovery 2.848 to 3.232 (trained policy) and 2.831 to 3.214 (averaged policy), single-network recovery
with tracking-regime statistics 1.002 to 1.100 and 1.000 to 1.099; gravity direction, single-network recovery 1.410 to
1.459 and 1.415 to 1.464, single-network recovery with tracking-regime statistics 0.833 to 0.871 and 0.832 to 0.870.

**Readings per training.** Table 4 gives every training's readings: this study's ten and the comparison trainings. The
tracking error over the 34 commanded clips is in metres, per set and as the mean of the three sets of the last
checkpoint; R, J (of the 100 placed starts) and F (of the 100 twins) per set; the commanded clips completed (of 34) and
the excluded clips completed (of 6) per set; the tracking error over the six excluded clips per set; the ends per
get-up window as ends in windows entered for the hidden get-up clips, fallAndGetUp1_subject4 and the commanded clips
with a get-up window, summed over the three sets; the tracking errors (one set each) at the checkpoints 1,000 and 500
iterations before the last; the supplementary value; and the range over the last three checkpoints (the largest minus
the smallest of the mean at the last checkpoint and those two values). "This study" is this study's trainings;
"MoE-actor study's", "pair study's" and "world-model study's" the trainings read from those studies.

| Condition | Seed | Training | Tracking error per set (m) | Mean (m) | R per set | Mean R | J per set | F per set | Commanded clips completed per set (of 34) | Excluded clips completed per set (of 6) | Tracking error over the six excluded clips per set (m) | Ends: hidden / fallAndGetUp1_subject4 / commanded with get-ups | 1,000 before (m) | 500 before (m) | Supplementary value (m) | Range over the last three checkpoints (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single-network recovery | 0 | this study | 0.03496, 0.03560, 0.03495 | 0.03517 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 33, 32, 34 | 6, 6, 5 | 0.05358, 0.05372, 0.05428 | 1 in 265 / 0 in 51 / 1 in 123 | 0.03433 | 0.03439 | 0.03463 | 0.00084 |
| single-network recovery with tracking-regime statistics | 0 | this study | 0.03341, 0.03330, 0.03388 | 0.03353 | 99, 99, 99 | 99.0 | 99, 98, 99 | 0, 0, 0 | 33, 33, 32 | 5, 6, 6 | 0.05603, 0.05402, 0.05431 | 0 in 273 / 1 in 40 / 0 in 125 | 0.03433 | 0.03414 | 0.03400 | 0.00079 |
| single-network recovery | 1 | this study | 0.03354, 0.03364, 0.03359 | 0.03359 | 98, 98, 98 | 98.0 | 97, 97, 97 | 1, 1, 0 | 34, 34, 34 | 4, 5, 5 | 0.05535, 0.05548, 0.05488 | 3 in 243 / 1 in 48 / 0 in 129 | 0.03438 | 0.03346 | 0.03381 | 0.00092 |
| single-network recovery with tracking-regime statistics | 1 | this study | 0.03430, 0.03437, 0.03423 | 0.03430 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 34, 34, 34 | 6, 5, 6 | 0.05468, 0.05764, 0.05486 | 1 in 257 / 0 in 51 / 0 in 129 | 0.03454 | 0.03488 | 0.03457 | 0.00058 |
| single-network recovery | 2 | this study | 0.03448, 0.03445, 0.03448 | 0.03447 | 98, 98, 97 | 97.7 | 98, 98, 97 | 0, 0, 0 | 34, 34, 34 | 4, 4, 5 | 0.05686, 0.05677, 0.05661 | 5 in 215 / 0 in 51 / 0 in 129 | 0.03579 | 0.03473 | 0.03500 | 0.00132 |
| single-network recovery with tracking-regime statistics | 2 | this study | 0.03384, 0.03371, 0.03413 | 0.03389 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 33, 33, 33 | 6, 6, 6 | 0.05519, 0.05544, 0.05523 | 0 in 273 / 0 in 51 / 0 in 128 | 0.03417 | 0.03351 | 0.03386 | 0.00066 |
| single-network recovery | 3 | this study | 0.03377, 0.03391, 0.03379 | 0.03382 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 34, 34, 34 | 5, 5, 5 | 0.05438, 0.05426, 0.05453 | 3 in 249 / 0 in 51 / 0 in 129 | 0.03408 | 0.03366 | 0.03386 | 0.00042 |
| single-network recovery with tracking-regime statistics | 3 | this study | 0.03444, 0.03445, 0.03442 | 0.03444 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 34, 34 | 6, 6, 5 | 0.05519, 0.05506, 0.05514 | 1 in 265 / 0 in 51 / 0 in 129 | 0.03456 | 0.03430 | 0.03444 | 0.00026 |
| single-network recovery | 4 | this study | 0.03524, 0.03382, 0.03388 | 0.03431 | 99, 99, 99 | 99.0 | 98, 98, 98 | 0, 0, 0 | 33, 34, 33 | 6, 6, 6 | 0.05476, 0.05479, 0.05476 | 0 in 273 / 0 in 51 / 0 in 124 | 0.03421 | 0.03381 | 0.03411 | 0.00050 |
| single-network recovery with tracking-regime statistics | 4 | this study | 0.03253, 0.03235, 0.03231 | 0.03239 | 99, 99, 99 | 99.0 | 98, 98, 98 | 1, 1, 1 | 34, 34, 34 | 6, 6, 6 | 0.05322, 0.05328, 0.05333 | 0 in 273 / 0 in 51 / 0 in 129 | 0.03371 | 0.03395 | 0.03335 | 0.00156 |
| tracking-only | 0 | MoE-actor study's | 0.02746, 0.02743, 0.02744 | 0.02744 | 95, 91, 92 | 92.7 | 94, 89, 90 | 0, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.04032, 0.04031, 0.04016 | 0 in 273 / 0 in 51 / 0 in 129 | 0.02822 | 0.02742 | 0.02769 | 0.00081 |
| tracking-only | 1 | MoE-actor study's | 0.02709, 0.02745, 0.02743 | 0.02732 | 64, 69, 65 | 66.0 | 60, 64, 65 | 0, 0, 0 | 34, 33, 33 | 6, 6, 6 | 0.03921, 0.03920, 0.03919 | 0 in 273 / 0 in 51 / 0 in 127 | 0.02831 | 0.02770 | 0.02778 | 0.00099 |
| tracking-only | 2 | MoE-actor study's | 0.02713, 0.02716, 0.02719 | 0.02716 | 79, 76, 81 | 78.7 | 75, 73, 78 | 0, 0, 0 | 34, 34, 34 | 6, 6, 5 | 0.03890, 0.03886, 0.03921 | 1 in 270 / 0 in 51 / 0 in 129 | 0.02852 | 0.02789 | 0.02786 | 0.00136 |
| tracking-only | 3 | MoE-actor study's | 0.02762, 0.02765, 0.02763 | 0.02763 | 92, 94, 95 | 93.7 | 91, 94, 94 | 0, 0, 1 | 34, 34, 34 | 6, 5, 6 | 0.04086, 0.05634, 0.04067 | 1 in 258 / 0 in 51 / 0 in 129 | 0.02858 | 0.02789 | 0.02803 | 0.00094 |
| tracking-only | 4 | MoE-actor study's | 0.02712, 0.02718, 0.02710 | 0.02713 | 82, 85, 88 | 85.0 | 81, 83, 82 | 1, 0, 0 | 34, 34, 34 | 6, 6, 6 | 0.03920, 0.03916, 0.03911 | 0 in 273 / 0 in 51 / 0 in 129 | 0.02749 | 0.02720 | 0.02727 | 0.00035 |
| single-network recovery | 0 | MoE-actor study's | 0.03424, 0.03422, 0.03408 | 0.03418 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 34, 34, 34 | 5, 5, 5 | 0.05446, 0.05413, 0.05418 | 3 in 213 / 0 in 51 / 0 in 129 | 0.03376 | 0.03398 | 0.03397 | 0.00042 |
| single-network recovery | 0 | pair study's | 0.03431, 0.03431, 0.03429 | 0.03430 | 99, 99, 99 | 99.0 | 97, 97, 97 | 1, 1, 1 | 34, 34, 34 | 4, 4, 4 | 0.05677, 0.05695, 0.05668 | 4 in 241 / 2 in 49 / 0 in 129 | 0.03460 | 0.03452 | 0.03447 | 0.00029 |
| single-network recovery | 0 | world-model study's | 0.03424, 0.03422, 0.03426 | 0.03424 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 34, 34 | 5, 5, 5 | 0.05349, 0.05358, 0.05381 | 3 in 252 / 0 in 51 / 0 in 129 | 0.03461 | 0.03400 | 0.03428 | 0.00060 |
| single-network recovery | 1 | MoE-actor study's | 0.03589, 0.03571, 0.03569 | 0.03576 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 0, 0 | 32, 34, 34 | 6, 6, 5 | 0.05735, 0.05770, 0.05795 | 1 in 253 / 0 in 51 / 0 in 129 | 0.03656 | 0.03528 | 0.03587 | 0.00128 |
| single-network recovery | 1 | pair study's | 0.03586, 0.03570, 0.03573 | 0.03576 | 97, 97, 97 | 97.0 | 97, 97, 97 | 0, 0, 0 | 34, 34, 34 | 5, 5, 6 | 0.05511, 0.05512, 0.05522 | 2 in 251 / 0 in 51 / 0 in 129 | 0.03580 | 0.03501 | 0.03553 | 0.00079 |
| single-network recovery | 1 | world-model study's | 0.03265, 0.03264, 0.03267 | 0.03265 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 33, 33, 33 | 5, 6, 6 | 0.05414, 0.05407, 0.05412 | 1 in 271 / 0 in 51 / 0 in 126 | 0.03337 | 0.03375 | 0.03326 | 0.00110 |
| single-network recovery | 2 | MoE-actor study's | 0.03282, 0.03284, 0.03299 | 0.03288 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 34, 34 | 5, 6, 5 | 0.05416, 0.05328, 0.05385 | 0 in 273 / 2 in 25 / 0 in 129 | 0.03358 | 0.03339 | 0.03328 | 0.00069 |
| single-network recovery | 3 | MoE-actor study's | 0.03543, 0.03556, 0.03489 | 0.03529 | 98, 98, 98 | 98.0 | 98, 98, 98 | 0, 1, 0 | 33, 32, 34 | 6, 6, 6 | 0.05628, 0.05619, 0.05585 | 0 in 273 / 0 in 51 / 0 in 125 | 0.03534 | 0.03481 | 0.03515 | 0.00053 |
| single-network recovery | 4 | MoE-actor study's | 0.03215, 0.03221, 0.03212 | 0.03216 | 99, 99, 99 | 99.0 | 99, 99, 99 | 0, 0, 0 | 34, 33, 34 | 5, 5, 5 | 0.05452, 0.05403, 0.05414 | 0 in 219 / 0 in 51 / 0 in 129 | 0.03258 | 0.03251 | 0.03242 | 0.00042 |

**Outcome: the declared reading.** All ten trainings reached iteration 7,000 and passed the check that the option takes
effect, so the rules are read. Table 5 gives, at each seed, single-network recovery / single-network recovery with
tracking-regime statistics and, in brackets, d, at the last checkpoint (the means of Table 4).

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d (m) | Seeds with d > 0 | Seeds with d < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking error (m) | 0.03517 / 0.03353 (d +0.00164) | 0.03359 / 0.03430 (d -0.00071) | 0.03447 / 0.03389 (d +0.00058) | 0.03382 / 0.03444 (d -0.00062) | 0.03431 / 0.03239 (d +0.00192) | +0.00056 | 3 | 2 |
| R (mean of three sets) | 99.0 / 99.0 | 98.0 / 98.0 | 97.7 / 99.0 | 98.0 / 99.0 | 99.0 / 99.0 | | | |

- **Tracking error.** The mean of d is +0.00056 m, strictly between -0.001 m and 0.001 m: the rule reads "do not change
  it".
- **Getting up.** At every seed R with tracking-regime statistics is at least R of single-network recovery minus 5: the
  rule reads "keeps getting up".
- **Answer.** Tracking-regime statistics do not lower the tracking error by 0.003 m or more, so the answer is no, with
  the rule's reading "do not change it".

**Description, written after the results were known, without a rule: what the option changed, and what it did not.**
With the option, the relative standard deviation of the root orientation relative to the reference is 1.002 to 1.100
(trained policy) and 1.000 to 1.099 (averaged policy) at the five seeds, against 2.848 to 3.232 and 2.831 to 3.214 for
this study's single-network recovery (Tables 3a and 3b). With the quotient of Table 2, this is what the option is meant
to do: the trained policy's statistics are updated from tracking controls only, and for this group their standard
deviation is 1.002 to 1.100 times that of the tracking-only training of the same seed (1.000 to 1.099 for the averaged
policy; for the gravity direction, see the next paragraph). What the policy receives while the robot tracks was not
read; it is on about the scale of a tracking-only policy only if the tracking controls of a recovery training have the
observations of a tracking-only training, the assumption the declaration states as untested. At the same five seeds,
the tracking error did not change by the declared rule ("do not change it"), and R stayed at 98 to 99 (Table 5).

**Description, written after the results were known, without a rule: the gravity direction.** With the option, the
relative standard deviation of the gravity direction is 0.833 to 0.871 (trained policy) and 0.832 to 0.870 (averaged
policy): below that of the tracking-only training of the same seed, and not at 1, while without the option it is 1.410
to 1.459 and 1.415 to 1.464 (Tables 3a and 3b). The joint velocities (0.889 to 0.932) and the angular velocity (0.874
to 0.942) are also below 1 with the option, as they are without it (0.902 to 0.936 and 0.907 to 0.975; trained policy,
Table 3a). This study does not establish a cause. It bears on an assumption of the declaration, stated there as
untested: that the tracking controls of a recovery training have the statistics of a tracking-only training. In the
trainings with the option, whose statistics come from tracking controls only, the gravity direction's standard
deviation is not that of the tracking-only training. Whether the same holds for the tracking controls of the trainings
without the option is not read, and the size of the normalized observations outside the tracking regime was not read
in these trainings.

**Description, written after the results were known, without a rule: the size of the differences between repeated
trainings, with declared numbers only.** This study's trainings of single-network recovery are repeats, with identical
stored arguments, of the MoE-actor study's trainings of single-network recovery at the same seeds (Declaration,
Conditions: at seeds 2 to 4 the MoE-actor study's ran at a revision whose `src/` and `tools/` equal those of this
branch's base, at seeds 0 and 1 at revision 8ad67d9d324c, whose differences the learning-rate page's revisions table
gives). This study's minus the MoE-actor study's tracking error is +0.00099, -0.00217, +0.00159, -0.00147 and +0.00215 m
at seeds 0 to 4 (Table 7), while the largest |d| is 0.00192 m (Table 5). The rule reads "lower it" when the mean of d is
0.003 m or more with d positive at four or five seeds; the mean of d is +0.00056 m and no d reaches 0.003 m, so the rule
does not read "lower it". No statistic was declared that would exclude a true lowering of a given size. A lowering of
about 0.001 m is neither shown nor excluded: the differences between repeated trainings are 0.00099 to 0.00217 m in
size.

**Without a rule: share of the tracking cost.** The tracking cost of each of this study's single-network recovery
trainings is its tracking error minus that of the MoE-actor study's tracking-only training of the same seed (Table 4,
mean of three sets). The share is the mean of d divided by the mean of these five costs.

Table 6:

| Seed | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| tracking cost of this study's single-network recovery training (m) | 0.00772 | 0.00627 | 0.00731 | 0.00619 | 0.00718 |
| tracking error of the MoE-actor study's tracking-only training (m) | 0.02744 | 0.02732 | 0.02716 | 0.02763 | 0.02713 |

Mean of d +0.00056 m; mean tracking cost 0.00693 m; share 0.081.

**Without a rule: this study's single-network recovery trainings beside the trainings they repeat.** Table 7 gives the
tracking error at 7,000 iterations (mean of three sets) of this study's single-network recovery training beside each
training of single-network recovery with identical arguments at the same seed, the stored arguments that differ (keys
other than the seed and the output folder) and the revision the comparison training ran at.

| Seed | This study's training (m) | Comparison training | Its tracking error (m) | This study's minus the comparison training's (m) | Arguments that differ; revision |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.03517 | MoE-actor study's | 0.03418 | +0.00099 | none; 8ad67d9 |
| 0 | 0.03517 | pair study's | 0.03430 | +0.00087 | checkpoint interval 100 instead of 500; f29424a |
| 0 | 0.03517 | world-model study's | 0.03424 | +0.00093 | none; e692ba9 |
| 1 | 0.03359 | MoE-actor study's | 0.03576 | -0.00217 | none; 8ad67d9 |
| 1 | 0.03359 | pair study's | 0.03576 | -0.00218 | checkpoint interval 100 instead of 500; f29424a |
| 1 | 0.03359 | world-model study's | 0.03265 | +0.00094 | none; e692ba9 |
| 2 | 0.03447 | MoE-actor study's | 0.03288 | +0.00159 | none; 806f97f |
| 3 | 0.03382 | MoE-actor study's | 0.03529 | -0.00147 | none; 806f97f |
| 4 | 0.03431 | MoE-actor study's | 0.03216 | +0.00215 | none; 806f97f |

The pair study's training at seed 0 also has a second reading at 7,000 iterations, from rollouts on an RTX 4090 and a
different reader revision, with a tracking error of 0.03450 m against the 0.03430 m used here (the reading that the
learning-rate study also used). It is not used; which of the differences between the two readings accounts for this
is not established.

**Without a rule: J, F, the clips completed and the excluded clips** are in Table 4; no rule reads them.

**Exploratory: second reading (supplementary values).** The tracking errors are replaced by the supplementary values
(Table 4). Each seed cell: single-network recovery / single-network recovery with tracking-regime statistics (d).

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d (m) | Seeds with d > 0 | Seeds with d < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking error (m) | 0.03463 / 0.03400 (d +0.00063) | 0.03381 / 0.03457 (d -0.00076) | 0.03500 / 0.03386 (d +0.00114) | 0.03386 / 0.03444 (d -0.00058) | 0.03411 / 0.03335 (d +0.00076) | +0.00024 | 3 | 2 |
| R (mean of three sets) | 99.0 / 99.0 | 98.0 / 98.0 | 97.7 / 99.0 | 98.0 / 99.0 | 99.0 / 99.0 | | | |

The tracking error rule reads "do not change it". The rules program did not read the getting-up rule a second time (the
supplementary value is defined for the tracking error only) and gave this reading's answer, no, with the getting-up
reading of the last checkpoint, "keeps getting up".

**Exploratory, added after every value was known and after an independent check asked for it: the getting-up rule
read on the three checkpoints.** R of each of this study's trainings at the checkpoints 6,000 and 6,500 (one set each)
and 7,000 (mean of three sets), and their mean; the rule is read at each checkpoint alone and on the mean of the three
values, that mean formed for R by analogy with the supplementary value. Each cell: single-network recovery /
single-network recovery with tracking-regime statistics. This reading is not made by the rules program; it applies
that program's getting-up rule and answer unchanged.

| R at | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Getting-up rule |
| --- | --- | --- | --- | --- | --- | --- |
| checkpoint 6,000 (one set) | 99.0 / 98.0 | 96.0 / 97.0 | 98.0 / 98.0 | 99.0 / 99.0 | 97.0 / 98.0 | keeps getting up |
| checkpoint 6,500 (one set) | 99.0 / 98.0 | 98.0 / 98.0 | 98.0 / 98.0 | 98.0 / 99.0 | 98.0 / 98.0 | keeps getting up |
| checkpoint 7,000 (mean of three sets) | 99.0 / 99.0 | 98.0 / 98.0 | 97.7 / 99.0 | 98.0 / 99.0 | 99.0 / 99.0 | keeps getting up |
| mean of the three checkpoints | 99.0 / 98.3 | 97.3 / 97.7 | 97.9 / 98.3 | 98.3 / 99.0 | 98.0 / 98.3 | keeps getting up |

The smallest per-seed difference, R with tracking-regime statistics minus R of single-network recovery, over the three
checkpoints is -1.0; the rule allows down to -5. With the tracking error rule of the second reading ("do not change
it") and this getting-up reading on the mean of the three checkpoints ("keeps getting up"), the answer of the second
reading is no, as the rules program gave it.

**Exploratory: third reading (sensitivity).** The value of single-network recovery at a seed, its tracking error and
its R, is replaced by the mean over this study's training and the comparison trainings of Table 7 at that seed.

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d (m) | Seeds with d > 0 | Seeds with d < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking error (m) | 0.03447 / 0.03353 (d +0.00094) | 0.03444 / 0.03430 (d +0.00014) | 0.03368 / 0.03389 (d -0.00022) | 0.03456 / 0.03444 (d +0.00012) | 0.03324 / 0.03239 (d +0.00084) | +0.00037 | 4 | 1 |
| R (mean of three sets) | 98.8 / 99.0 | 98.0 / 98.0 | 98.3 / 99.0 | 98.0 / 99.0 | 99.0 / 99.0 | | | |

The tracking error rule reads "do not change it", the getting-up rule "keeps getting up", and the answer is no.

**Exploratory, not declared, computed after every value was known: third reading without the pair study's
trainings**, whose checkpoint interval is 100 iterations instead of 500.

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d (m) | Seeds with d > 0 | Seeds with d < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking error (m) | 0.03453 / 0.03353 (d +0.00100) | 0.03400 / 0.03430 (d -0.00030) | 0.03368 / 0.03389 (d -0.00022) | 0.03456 / 0.03444 (d +0.00012) | 0.03324 / 0.03239 (d +0.00084) | +0.00029 | 3 | 2 |
| R (mean of three sets) | 98.7 / 99.0 | 98.3 / 98.0 | 98.3 / 99.0 | 98.0 / 99.0 | 99.0 / 99.0 | | | |

The tracking error rule reads "do not change it", the getting-up rule "keeps getting up", and the answer is no.

**What the results do not show.**

- **Cause.** The option changes the statistics of the policy's observation normalizer and nothing else, and the two
  conditions ran on different devices of one host machine (Table 1). The tracking error did not change by the declared
  rule; the study does not say why the change of scale of the root orientation relative to the reference did not
  change it by that rule.
- **The gravity direction.** Its relative standard deviation with the option is below 1; no cause is established, and
  the statistics of the tracking controls of the trainings without the option are not read.
- **Small effects.** This study's trainings of single-network recovery differ from the MoE-actor study's trainings they
  repeat with identical arguments by -0.00217 to +0.00215 m at one seed, and from the pair study's (checkpoint interval
  100 instead of 500) and the world-model study's trainings by -0.00218 to +0.00094 m (Table 7); a change of the
  tracking error of about 0.001 m is neither shown nor excluded.
- **Checkpoints.** The tracking error of one of this study's trainings moves over its last three checkpoints by up to
  0.00156 m (Table 4).
- **Simulation only.** The rollouts are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.
