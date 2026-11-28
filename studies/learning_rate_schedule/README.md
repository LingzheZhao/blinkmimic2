# A learning rate that decays within the training, in tracking-only and recovery training

**Question.** On BlinkMimic 2 the presets' own learning-rate schedule (the constant schedule) keeps the rate above 0.99
of its start up to 14,000 iterations; this study adds a schedule that decays within the training (the decaying schedule:
a cosine from the starting rate to 0.3 of it at the last iteration) and asks whether the tracking error of tracking-only
training, and the tracking error and the tracking cost of single-network recovery, are lower at 7,000 iterations with
the decaying schedule than with the constant schedule, whether the tracking cost is a matter of training length, and how
far apart repeated trainings and consecutive checkpoints of one training end. The tracking cost of single-network
recovery is its tracking error (the mean over the 34 clips used as commands) minus that of tracking-only training (the
same recipe without recovery) at the same seed, length and schedule. At one seed, d is the constant schedule's value
minus the decaying schedule's; the options of both schedules are in Declaration, Conditions.

**Answer.**

- **Rules at 7,000 iterations.** Against the constant schedule at 7,000 iterations, the decaying schedule does not
  lower the tracking error of tracking-only (mean d +0.00014 m; d > 0 at 3 of 5 seeds), the tracking error of
  single-network recovery (mean d -0.00153 m; d > 0 at 1 of 5 seeds) or its tracking cost (mean d -0.00168 m; d > 0 at
  1 of 5 seeds): the declared rule reads "does not lower it" for all three, its reading when the mean of d is below
  0.001 m. Each outcome carries one caveat: the kind of card (48 GB or 24 GB, the 24 GB cards in another host machine)
  is not separated from the schedule (last item).
- **Getting up.** Single-network recovery with the decaying schedule "keeps getting up" at 7,000 and at 14,000
  iterations, with the same caveat: at every seed its R, the number of the 100 placed starts that get up (trials that
  start with the robot placed at a low row of a get-up clip), is at least the constant schedule's R minus 5 (the
  decaying schedule's R minus the constant schedule's is -1 at the least).
- **Training length.** The rule reads "is not" for both schedules: r, the mean tracking cost at 14,000 iterations
  divided by that at 7,000 iterations over seeds 0 to 4, is 0.970 with the constant schedule (cost lower at 14,000
  iterations at 4 of 5 seeds) and 0.921 with the decaying schedule (3 of 5 seeds), and the rule reads "is not" when r is
  above 0.8. No rule compares the two values of r. Two statements qualify the outcome. First, tracking-only at 14,000
  iterations with the decaying schedule at seed 2 and with the constant schedule at seed 3 were trained after the other
  26 trainings had been read, and after the first version of this page (the earlier commit of this file, written when 26
  of the 28 trainings had run) had stated the tracking error each would need for each outcome of this rule (Declaration,
  Changes to the declaration). Second, the caveat on the cards takes this form here: at seeds 2 to 4 with the constant
  schedule and at seeds 0 and 1 with the decaying schedule, the two lengths ran on different kinds of card (Results,
  Outcome: training length).
- **Second readings (exploratory).** On the sensitivity reading (each value replaced by the mean over trainings with
  identical arguments) the three rules at 7,000 iterations also read "does not lower it" (mean d +0.00014 m for the
  tracking error of tracking-only, -0.00172 m for that of single-network recovery, -0.00187 m for its tracking cost). On
  the supplementary reading (the mean of the errors at the last three checkpoints) they also read "does not lower it"
  (+0.00046, -0.00190 and -0.00236 m in the same order). The training-length rule also reads "is not" for both schedules
  on both readings: r is 0.999 (constant) and 0.921 (decaying) on the sensitivity reading, and 0.995 and 0.911 on the
  supplementary reading. Both readings carry the same caveat.
- **Repeated trainings at seed 1 (without a rule).** Three trainings of single-network recovery at 7,000 iterations
  end 0.00088 m apart (decaying schedule) and 0.00311 m apart (constant schedule); one seed cannot decide whether a
  schedule changes that.
- **Per condition (without a rule).** Mean tracking error in m, constant / decaying schedule: tracking-only 0.02734 /
  0.02719 at 7,000 and 0.02533 / 0.02537 at 14,000 iterations; single-network recovery 0.03414 / 0.03532 and 0.03185 /
  0.03310. Table 10 gives the number of trainings of each cell; for single-network recovery at 7,000 iterations the two
  cells hold 9 and 7 trainings, so that pair is not a comparison of the schedules seed by seed.
- **Cards.** 4 of the 28 trainings ran on RTX 4090 cards with 48 GB and 24 on RTX 4090 cards with 24 GB in another host
  machine. The logged values of one condition and seed trained on both kinds are not equal; at iteration 100 their
  median and largest relative difference over the 31 logged columns lie within the range of three pairs of trainings on
  one kind of card. The two kinds are not shown to be equivalent.

This study trains BlinkMimic 2 with `python -m blinkmimic2.train`, rolls out the checkpoints with `tools/rollouts.py` on
the scene of the pair study, reads the rollouts with `studies/recovery_pair/readings.py` and
`studies/recovery_pair/groups.py`, and applies the declared rules with a program that is not part of this repository;
Tables 2 to 5 hold the per-seed values it reads. The hypothesis under test is that the presets' schedule, which keeps
the rate above 0.99 of its start, is the reason why, in the MoE-actor study, the tracking cost at 14,000 iterations was
0.989 and 0.782 times that at 7,000 iterations (seeds 0 and 1) and why repeated trainings end up to 0.00311 m apart
(Table 9). The floor 0.3 of the decaying schedule is that of this repository's release recipe (the trainer's default
`--phase`); the cosine over the whole training and its end at the last iteration, the training lengths, the seeds and
every threshold are this study's choices. The page continues the [study of StableMimic's mixture-of-experts (MoE)
actor](../moe_actor/README.md), whose "What the results do not show" lists that the learning rate is still at 0.998 of
its start at iteration 7,000. It uses the condition names of that page for tracking-only and single-network recovery
(see the opening paragraph of that page for how they relate to the [pair study](../recovery_pair/README.md)'s
conditions), and reads its trainings of both conditions at seeds 0 to 4 at 7,000 iterations and at seeds 0 and 1 at
14,000 iterations. As on those pages, a **command** is the 0.02 s frame of the motion library that the policy reads; R
counts the 100 placed starts that get up and E is the aligned body-position error in metres. The **tracking error
over the 34 commanded clips** is the mean of E over the 34 clips that recovery training uses as commands, and the
**tracking cost** of single-network recovery is that error minus tracking-only's at the same seed, training length and
schedule.

## Declaration

### Conditions

The learning rate at iteration `it` is `--lr` (0.0004 in every training) times the sum of `--lr_end` and (1 -
`--lr_end`) times one half of (1 + the cosine of (pi times `it` divided by `--lr_decay_iters`)), and `--lr` times
`--lr_end` from iteration `--lr_decay_iters` on (`lr_at` in `src/blinkmimic2/train.py`). The world model's, the
policy's (at 1.6 times, `--pi_lr_mult`) and the critic's optimizers follow it; the policy average (an exponential
moving average, EMA) has no optimizer.

- **The constant schedule** is the presets' own: `PRESET[baseline]` of
  [`scripts/presets.sh`](../../scripts/presets.sh), on which `PRESET[recovery_control]` and `PRESET[recovery]` are
  built, sets `--phase=` (empty) `--lr_decay_iters 250000 --lr_end 0.03`. The rate is 0.998 of its start at iteration
  7,000 and 0.993 at 14,000.
- **The decaying schedule** appends `--lr_decay_iters N --lr_end 0.3` to a preset, N being the training's number of
  iterations: the rate equals its start at iteration 0, is 0.65 of it at the middle (from the formula) and 0.3 of it
  at the last iteration. The release recipe (default `--phase`, 6,500 iterations) reaches 0.3 by iteration 6,200.

The study declared 28 trainings, with `--ckpt_every 500`; all 28 ran, the last two after the other 26 had been read
(Changes to the declaration).

| Condition and schedule | What it changes, against which preset | Length | Seeds | Trained in this study, or read from |
| --- | --- | --- | --- | --- |
| tracking-only, decaying | `PRESET[recovery_control]` plus `--lr_decay_iters 7000 --lr_end 0.3` | 7,000 | 0 to 4 | this study (5) |
| single-network recovery, decaying | `PRESET[recovery]` plus `--lr_decay_iters 7000 --lr_end 0.3` | 7,000 | 0 to 4, and a second and a third training at seed 1 | this study (7) |
| tracking-only, decaying | `PRESET[recovery_control]` plus `--iterations 14000 --lr_decay_iters 14000 --lr_end 0.3` | 14,000 | 0 to 4 | this study (5) |
| single-network recovery, decaying | `PRESET[recovery]` plus `--iterations 14000 --lr_decay_iters 14000 --lr_end 0.3` | 14,000 | 0 to 4 | this study (5) |
| tracking-only, constant | `PRESET[recovery_control]` | 7,000 | 0 to 4 | the MoE-actor study's tracking-only (5) |
| single-network recovery, constant | `PRESET[recovery]` | 7,000 | 0 to 4 | the MoE-actor study's single-network recovery (5) |
| tracking-only, constant | `PRESET[recovery_control]` plus `--iterations 14000` | 14,000 | 0, 1; 2 to 4 | seeds 0, 1: the MoE-actor study's twice the training length (2); seeds 2 to 4: this study (3) |
| single-network recovery, constant | `PRESET[recovery]` plus `--iterations 14000` | 14,000 | 0, 1; 2 to 4 | seeds 0, 1: the MoE-actor study's twice the training length (2); seeds 2 to 4: this study (3) |

The declared 28 trainings are the 22 of the first four table rows (10 at 7,000 iterations, 10 at 14,000 iterations and
the 2 further ones at seed 1) and the 6 new trainings of the last two rows. Tracking-only at 14,000 iterations with the
decaying schedule at seed 2, and with the constant schedule at seed 3, are the two trainings that ran last. The
sensitivity reading (Readings) also reads the pair study's and the world-model study's trainings of single-network
recovery at seeds 0 and 1 (the world-model study, in a separate pull request of this repository), which have the
arguments of single-network recovery with the constant schedule, except that the pair study's trainings stored a
checkpoint every 100 iterations instead of 500. The options of a condition come after the preset and `--ckpt_every 500`,
and the last value of a repeated option holds.

### Readings

The [MoE-actor study page](../moe_actor/README.md#readings) and the [pair-study page](../recovery_pair/README.md)
define R, J, F, C, E, the tracking error over the 34 commanded clips, the sensitivity reading and the supplementary
value. They are computed by `clip_group`, `read_set` and `pooled` of `studies/recovery_pair/groups.py` from the
records of `tools/rollouts.py` and `readings.py`; d, r and the rules are computed by a program that is not part of
this repository from the values of Tables 2 to 5. This page adds:

- **d.** The constant schedule's value minus the decaying schedule's at one seed, in metres, for a tracking error or a
  tracking cost. A positive d is a lower value with the decaying schedule.
- **r.** For one schedule, the mean tracking cost at 14,000 iterations divided by the mean tracking cost at 7,000
  iterations, each cost taken against tracking-only of the same seed, length and schedule.
- **Range over the last three checkpoints.** For one training, the largest minus the smallest of its tracking errors
  at the last checkpoint and at the checkpoints 500 and 1,000 iterations before it.
- **Last minus 1,000 before.** For one training, its tracking error at the last checkpoint minus that at the
  checkpoint 1,000 iterations before it.

### Decision rules

The declaration was written after the results of the MoE-actor study had been read and before any of this study's
trainings was started. Its rules are quoted below, with one reference to the MoE-actor study's question replaced by
words in brackets.

> With d the constant schedule's value minus the decaying schedule's at one seed, over seeds 0 to 4:
>
> - *Tracking error at 7,000 iterations*, read for tracking-only and for single-network recovery separately, and
>   *tracking cost at 7,000 iterations*: the decaying schedule "lowers it" if the mean of d is 0.003 m or more and
>   d is positive at four or five seeds; it "lowers it by less than 0.003 m" if the mean of d is at least 0.001 m
>   and below 0.003 m and d is positive at all five seeds; it "does not lower it" if the mean of d is below
>   0.001 m; otherwise "undecided".
> - *Training length*, read for each schedule separately on five seeds: with r the mean tracking cost at 14,000
>   iterations divided by the mean tracking cost at 7,000 iterations, the tracking cost is "a matter of training
>   length" if r is 0.5 or less and the cost at 14,000 iterations is below the cost at 7,000 at four or five
>   seeds; it "is not" if r is above 0.8; otherwise "undecided". The two-seed outcome [of the MoE-actor study] stays as
>   recorded.
> - *Getting up*: single-network recovery with the decaying schedule "keeps getting up" if at every seed its R is
>   at least the constant schedule's R minus 5.
> - *Repeated trainings and consecutive checkpoints* are reported without a rule: the largest minus the smallest
>   tracking error of the three decaying-schedule trainings at seed 1, beside the constant schedule's 0.0031 m;
>   per condition the number of trainings and the mean and standard deviation of their tracking errors; and, for
>   each training of single-network recovery, the largest minus the smallest tracking error over its last three
>   checkpoints. One seed trained three times cannot decide whether a schedule changes how far repeated
>   trainings differ, so no outcome is declared for it.
>
> Each rule is read a second time on the supplementary reading, and that second reading is exploratory. A
> training that ends on non-finite values is reported and not replaced.

The declaration also asks that each training's stored arguments and log confirm that the two schedule options took
effect with `--phase=` empty, and that the optimizers that follow the schedule be reported (Results). The comparison
trainings with the constant schedule were fixed in it as the table above gives them.

**Changes to the declaration.**

- **Trainings moved to 24 GB cards, with a check added (before any reading of a decaying-schedule training).** After 3
  of the 28 trainings had started on RTX 4090 cards with 48 GB, only one card of that kind was free, so the 28
  trainings would have run one after another. The trainings that had not started were moved to RTX 4090 cards with 24
  GB in another host machine, with every argument unchanged; the first training of single-network recovery with the
  decaying schedule at seed 1 was kept queued on the 48 GB cards, so that one condition and seed ran on both kinds.
  The change added a check: compare the logged values of the first 100 iterations of one condition and seed trained on
  both kinds; if they agree the two kinds are treated as one, if not every rule outcome is given with a caveat.
- **The check's premise was wrong (after the results).** The check took the first 100 iterations to be the iterations
  over which two trainings of one seed agree on one kind of card. The log has one line every 100 iterations, and two
  trainings with identical arguments on one kind of card already differ in that line (Results, Table 6). The threshold
  is not redefined, and every rule outcome on this page carries the caveat.
- **Getting up read at each length (made when the readings were tabulated, after the results).** The rule names no
  training length; it is read at 7,000 and at 14,000 iterations separately. The supplementary reading is defined for
  the tracking error only, so the rule is not read a second time on it.
- **Two trainings trained after the other 26 had been read (after the results).** When the trainings were moved to the
  24 GB cards, the submissions to the cluster of tracking-only at 14,000 iterations with the decaying schedule at seed 2
  and with the constant schedule at seed 3 were refused by an automatic permission check. These two were submitted again
  only after the person who holds the cluster account had approved it, about nine hours later. By then the other 26
  trainings had been read, and the first version of this page had given the training-length rule as "cannot be read as
  declared" together with the tracking error that each of the two trainings would need for each outcome (Results, the
  "Without a rule" paragraph that begins "Arithmetic on the declared training-length rule"). Each of the two was then
  trained once, as it had been prepared before the refusal: with the declared arguments, the code revision of the other
  trainings, and a 24 GB card, the kind on which single-network recovery ran at the same seed, length and schedule. The
  rule and its thresholds were not changed.

## Commands, in order

Run from the repository root, in this repository's environment. The trainings, rollouts and readings ran at the
revisions of the revisions table in Results. `RUNS`, `STUDY`, `OUT`, `DIR`, `NAME`, `S`, `SCENE`, `NABLAMIMIC`,
`READER` and the revision variables are those of [the MoE-actor study page](../moe_actor/README.md#commands-in-order).
NablaMimic, the [fork](https://github.com/LingzheZhao/NablaMimic) that trains through a differentiable physics
simulator, is a repository separate from this one.

1. **Trainings**, each on one RTX 4090 (Table 1 gives the kind of card per condition, schedule, length and seed).
   Single-network recovery with the decaying schedule at 7,000 iterations; `BONES_LIB` is the pair study's
   `--bones_lib` string:

   ```bash
   source scripts/presets.sh
   python -m blinkmimic2.train --log_dir $RUNS/NAME --seed $S --bones_list= --motion_dir $DIR \
       --bones_lib $BONES_LIB ${PRESET[recovery]} --ckpt_every 500 --lr_decay_iters 7000 --lr_end 0.3
   ```

   The other trainings vary these options. Tracking-only takes `${PRESET[recovery_control]}` in place of
   `${PRESET[recovery]}`. At 14,000 iterations the decaying schedule adds `--iterations 14000` and takes
   `--lr_decay_iters 14000`. The constant schedule at 14,000 iterations is the preset with `--iterations 14000` and no
   schedule option. The seed `S` is 0 to 4; seed 1 of single-network recovery with the decaying schedule at 7,000
   iterations was trained three times with these arguments. The 28 trainings ran on cards of the two kinds as Table 1
   gives.
2. **Rollouts**, as step 2 of the MoE-actor study page, unchanged, on one 24 GB RTX 3090 per batch: three sets at the
   last checkpoint (7,000 or 14,000) and one set at each of the two checkpoints 500 and 1,000 iterations before it.
   Five batches of rollouts stopped before any rollout because the RTX 3090 they were given was already in use, and
   were run again unchanged.
3. **Readings**, as step 3 of that page, unchanged, on the CPU.
4. **Rules**, as step 4 of that page, from the values of Tables 2 to 5.

## What the study does not show

- **One schedule.** One decaying schedule was trained: a cosine to 0.3 of the starting rate at the last iteration; no
  other floor or shape.
- **Two kinds of card.** The trainings ran on cards with 48 GB and with 24 GB in another host machine, and the check
  across them does not separate the kind of card from the schedule (Results). For the training-length rule the kind of
  card also differs between the two lengths, at seeds 2 to 4 with the constant schedule and at seeds 0 and 1 with the
  decaying schedule.
- **Two trainings made after the others were read.** Tracking-only at 14,000 iterations with the decaying schedule at
  seed 2 and with the constant schedule at seed 3 were trained after the other 26 trainings had been read, and after the
  first version of this page had given the tracking error each would need for each outcome of the training-length rule
  (Changes to the declaration). The rule's outcome for each schedule rests on one of them.
- **Few trainings.** Every condition, schedule, length and seed has one training, except single-network recovery at
  7,000 iterations at seed 1 (three per schedule) and the sensitivity reading's extra trainings.
- **Small differences.** Trainings of single-network recovery with the constant schedule at one seed (identical
  arguments except the checkpoint interval of the pair study's) differ by up to 0.00311 m (Table 9).
- **Rules at 7,000 iterations.** The rules on d for the tracking error and for the tracking cost are declared at 7,000
  iterations; no rule on d is declared for 14,000 iterations (Table 12). The training-length rule compares the tracking
  cost at 14,000 iterations with that at 7,000.
- **Earlier revision.** The constant-schedule trainings at 14,000 iterations and seeds 0 and 1 come from an earlier
  revision of the code (revisions table).
- **Simulation only.** The readings are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.

## Results

**Revisions and cards.** The trainings, rollouts and readings ran while the code was being written, at the revisions
below, which are not in this branch's history; the last row is a revision of NablaMimic (the fork named in Commands).
The last column says, from a diff restricted to the code that the trainings, rollouts and readings of each revision
execute, how each differs from this branch's code. This branch adds only this page to the MoE-actor study's branch.

| Revision that ran | What it trained, computed or read | How its code differs from this branch's, in the code those commands execute |
| --- | --- | --- |
| 806f97fbea35 | The 28 trainings of this study and the rollouts of their checkpoints; the MoE-actor study's trainings at seeds 2 to 4 | none |
| 8ad67d9d324c | The MoE-actor study's trainings at seeds 0 and 1, at 7,000 and at 14,000 iterations, and their rollouts | Names in the policy, functions, stored checkpoint keys, per-episode flag, buffer field and log columns of the MoE actor differed; the log columns held the same values in the same order; no cited value depends on these differences |
| f29424a6666c | The pair study's trainings of single-network recovery (seeds 0 and 1) and the rollouts of their checkpoints at 6,000 and 6,500 iterations (read in Tables 2 and 9 to 11) | This branch adds the MoE actor behind `--moe` and `--moe_expert_hidden` and restructures statements on the path of a single-network training and a rollout; without those options the parameters, random draws and values are the same; no change of behaviour |
| e692ba9baac8 | The world-model study's trainings of single-network recovery (seeds 0 and 1) and the rollouts of their checkpoints (read in Tables 2 and 9 to 11); `readings.py` and `groups.py` for 2 of the 54 readings of the comparison trainings | Holds the world-model study's code (absent from this branch) behind options these trainings did not pass; this branch's MoE actor is behind `--moe`; without these options both train and roll out the same, same random draws; no change of behaviour |
| 33125c24b8e6 | `readings.py` and `groups.py` for every reading of this study's trainings and for 42 of the 54 readings of the comparison trainings; the rollouts of the pair study's checkpoints at 7,000 iterations | `tools/rollouts.py` is this branch's; the modules under `src/blinkmimic2` lack the MoE actor and hold world-model functions that the rollouts do not call, so a single-network checkpoint is rolled out the same; no change of behaviour |
| de06c97b28ec | `readings.py` and `groups.py` for 10 of the 54 readings of the comparison trainings | The reading code is that of 33125c24b8e6: `readings.py`, `groups.py` and the modules it imports have this branch's executable code, except that the robot's constants define one more tuple of link names, which the readings do not read; no change of behaviour |
| 369a2833050b | NablaMimic's `studies/recovery/readings_core.py`, which `readings.py` calls at every reading | none: `readings.py` loads the same file from NablaMimic at this revision, and the file is the same on NablaMimic's published `recovery-pair-study` branch |

Further code differences, by row of the table. Second row: one option-check message was worded differently, and
`--moe_expert_hidden` did not exist and these trainings do not pass it. Third row: its `src`, `scripts` and `tools` are
those of the pull request revision that the pair-study page names. Fourth row: its `readings.py` and `groups.py` have
this branch's executable code. Fifth row: `readings.py` and the modules that `groups.py` imports are this branch's, and
`groups.py` has this branch's executable code.

The 28 trainings and the readings of all of them ran: each exited with code 0 and without a non-finite update, and all
84 of their readings exist. The four decaying-schedule trainings at 7,000 iterations and seeds 0 and 1 (both conditions;
for single-network recovery at seed 1 the first of its three) ran on RTX 4090 cards with 48 GB, like every
constant-schedule training of the MoE-actor study; the other 24 ran on RTX 4090 cards with 24 GB, in another host
machine. Trainings ran at a 450 W power limit (the pair study's at 350 W); rollouts ran on RTX 3090 cards with 24 GB.
The memory in use during training is 12,222 to 12,322 MiB for tracking-only and 12,606 to 12,670 MiB for single-network
recovery; in 7 of the 46 trainings read here (the 28 of this study and 18 comparison trainings) one 5-second sample of
13,672 to 23,440 MiB precedes the first line of the training log, four of the seven on cards with 24 GB (each card has
24,564 MiB; the largest sample there is 23,440 MiB). No training failed for memory. The last two trainings of the
declaration ran after the other 26 had been read (Declaration, Changes to the declaration).

**Schedule check.** The stored arguments of the decaying-schedule trainings give `lr` 0.0004, `lr_end` 0.3,
`lr_decay_iters` equal to the training's iterations (7,000 or 14,000) and `phase` empty. The logged rate is 0.3000 of
its start at the last iteration (0.00012 for the world model and the critic, 0.000192 for the policy) and follows
`lr_at` to within 4e-6 relative. The constant-schedule trainings store `lr_end` 0.03 and `lr_decay_iters` 250000;
their logged rate is 0.9981 of its start at the last iteration of 7,000 and 0.9925 at 14,000. The world model's, the
policy's and the critic's optimizers follow the schedule.

Table 1 gives which kind of card each condition, schedule, length and seed ran on.

| Condition, schedule, length | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| tracking-only and single-network recovery, constant, 7,000 | 48 GB | 48 GB | 48 GB | 48 GB | 48 GB |
| tracking-only and single-network recovery, decaying, 7,000 | 48 GB | 48 GB | 24 GB | 24 GB | 24 GB |
| tracking-only, constant, 14,000 | 48 GB | 48 GB | 24 GB | 24 GB | 24 GB |
| single-network recovery, constant, 14,000 | 48 GB | 48 GB | 24 GB | 24 GB | 24 GB |
| tracking-only, decaying, 14,000 | 24 GB | 24 GB | 24 GB | 24 GB | 24 GB |
| single-network recovery, decaying, 14,000 | 24 GB | 24 GB | 24 GB | 24 GB | 24 GB |

The second and third trainings of single-network recovery with the decaying schedule at seed 1 ran on 24 GB cards, the
first on a 48 GB card. The pair study's and the world-model study's trainings ran on 48 GB cards.

Table 2 gives every training's last checkpoint and the two checkpoints before it. The tracking error over the 34
commanded clips is in metres, the mean of three sets with the smallest and the largest of the sets in brackets; R gives
the three sets; "500 before" and "1,000 before" are the tracking errors (one set each) at the checkpoints 500 and 1,000
iterations before the last; "Supplementary" is the supplementary value. The pair study's and the world-model study's
trainings are named in "Training"; "this study", "first", "second" and "third" are the 28 trainings of this study, and
"MoE-actor study's" the trainings read from that study.

| Condition | Schedule | Length | Seed | Training | Card | Tracking error (m), mean (smallest–largest set) | R | 1,000 before | 500 before | Supplementary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking-only | decaying | 7,000 | 0 | this study | 48 GB | 0.02703 (0.02701–0.02705) | 97, 92, 95 | 0.02711 | 0.02712 | 0.02709 |
| tracking-only | decaying | 7,000 | 1 | this study | 48 GB | 0.02767 (0.02764–0.02772) | 98, 98, 97 | 0.02750 | 0.02736 | 0.02751 |
| tracking-only | decaying | 7,000 | 2 | this study | 24 GB | 0.02836 (0.02828–0.02847) | 87, 80, 85 | 0.02809 | 0.02840 | 0.02828 |
| tracking-only | decaying | 7,000 | 3 | this study | 24 GB | 0.02657 (0.02656–0.02659) | 94, 96, 97 | 0.02713 | 0.02657 | 0.02676 |
| tracking-only | decaying | 7,000 | 4 | this study | 24 GB | 0.02634 (0.02632–0.02636) | 96, 98, 98 | 0.02700 | 0.02680 | 0.02671 |
| tracking-only | constant | 7,000 | 0 | MoE-actor study's | 48 GB | 0.02744 (0.02743–0.02746) | 95, 91, 92 | 0.02822 | 0.02742 | 0.02769 |
| tracking-only | constant | 7,000 | 1 | MoE-actor study's | 48 GB | 0.02732 (0.02709–0.02745) | 64, 69, 65 | 0.02831 | 0.02770 | 0.02778 |
| tracking-only | constant | 7,000 | 2 | MoE-actor study's | 48 GB | 0.02716 (0.02713–0.02719) | 79, 76, 81 | 0.02852 | 0.02789 | 0.02786 |
| tracking-only | constant | 7,000 | 3 | MoE-actor study's | 48 GB | 0.02763 (0.02762–0.02765) | 92, 94, 95 | 0.02858 | 0.02789 | 0.02803 |
| tracking-only | constant | 7,000 | 4 | MoE-actor study's | 48 GB | 0.02713 (0.02710–0.02718) | 82, 85, 88 | 0.02749 | 0.02720 | 0.02727 |
| single-network recovery | decaying | 7,000 | 0 | this study | 48 GB | 0.03494 (0.03487–0.03505) | 98, 98, 98 | 0.03718 | 0.03656 | 0.03622 |
| single-network recovery | decaying | 7,000 | 1 | first | 48 GB | 0.03468 (0.03451–0.03490) | 98, 98, 98 | 0.03574 | 0.03544 | 0.03529 |
| single-network recovery | decaying | 7,000 | 1 | second | 24 GB | 0.03511 (0.03506–0.03519) | 99, 99, 99 | 0.03499 | 0.03693 | 0.03568 |
| single-network recovery | decaying | 7,000 | 1 | third | 24 GB | 0.03423 (0.03422–0.03423) | 98, 98, 98 | 0.03539 | 0.03537 | 0.03500 |
| single-network recovery | decaying | 7,000 | 2 | this study | 24 GB | 0.03555 (0.03551–0.03558) | 98, 98, 98 | 0.03688 | 0.03663 | 0.03635 |
| single-network recovery | decaying | 7,000 | 3 | this study | 24 GB | 0.03657 (0.03648–0.03675) | 99, 99, 99 | 0.03772 | 0.03567 | 0.03665 |
| single-network recovery | decaying | 7,000 | 4 | this study | 24 GB | 0.03619 (0.03598–0.03634) | 98, 98, 98 | 0.03527 | 0.03561 | 0.03569 |
| single-network recovery | constant | 7,000 | 0 | MoE-actor study's | 48 GB | 0.03418 (0.03408–0.03424) | 98, 98, 98 | 0.03376 | 0.03398 | 0.03397 |
| single-network recovery | constant | 7,000 | 0 | pair study's | 48 GB | 0.03430 (0.03429–0.03431) | 99, 99, 99 | 0.03460 | 0.03452 | 0.03447 |
| single-network recovery | constant | 7,000 | 0 | world-model study's | 48 GB | 0.03424 (0.03422–0.03426) | 99, 99, 99 | 0.03461 | 0.03400 | 0.03428 |
| single-network recovery | constant | 7,000 | 1 | MoE-actor study's | 48 GB | 0.03576 (0.03569–0.03589) | 98, 98, 98 | 0.03656 | 0.03528 | 0.03587 |
| single-network recovery | constant | 7,000 | 1 | pair study's | 48 GB | 0.03576 (0.03570–0.03586) | 97, 97, 97 | 0.03580 | 0.03501 | 0.03553 |
| single-network recovery | constant | 7,000 | 1 | world-model study's | 48 GB | 0.03265 (0.03264–0.03267) | 99, 99, 99 | 0.03337 | 0.03375 | 0.03326 |
| single-network recovery | constant | 7,000 | 2 | MoE-actor study's | 48 GB | 0.03288 (0.03282–0.03299) | 99, 99, 99 | 0.03358 | 0.03339 | 0.03328 |
| single-network recovery | constant | 7,000 | 3 | MoE-actor study's | 48 GB | 0.03529 (0.03489–0.03556) | 98, 98, 98 | 0.03534 | 0.03481 | 0.03515 |
| single-network recovery | constant | 7,000 | 4 | MoE-actor study's | 48 GB | 0.03216 (0.03212–0.03221) | 99, 99, 99 | 0.03258 | 0.03251 | 0.03242 |
| tracking-only | decaying | 14,000 | 0 | this study | 24 GB | 0.02523 (0.02522–0.02524) | 88, 84, 84 | 0.02553 | 0.02543 | 0.02540 |
| tracking-only | decaying | 14,000 | 1 | this study | 24 GB | 0.02526 (0.02523–0.02529) | 78, 81, 83 | 0.02499 | 0.02516 | 0.02514 |
| tracking-only | decaying | 14,000 | 2 | this study | 24 GB | 0.02577 (0.02577–0.02578) | 80, 85, 82 | 0.02560 | 0.02582 | 0.02573 |
| tracking-only | decaying | 14,000 | 3 | this study | 24 GB | 0.02522 (0.02520–0.02523) | 95, 95, 96 | 0.02520 | 0.02497 | 0.02513 |
| tracking-only | decaying | 14,000 | 4 | this study | 24 GB | 0.02536 (0.02534–0.02539) | 91, 90, 91 | 0.02560 | 0.02550 | 0.02549 |
| tracking-only | constant | 14,000 | 0 | MoE-actor study's | 48 GB | 0.02524 (0.02520–0.02529) | 63, 73, 62 | 0.02563 | 0.02532 | 0.02540 |
| tracking-only | constant | 14,000 | 1 | MoE-actor study's | 48 GB | 0.02550 (0.02546–0.02554) | 77, 83, 88 | 0.02590 | 0.02549 | 0.02563 |
| tracking-only | constant | 14,000 | 2 | this study | 24 GB | 0.02486 (0.02480–0.02495) | 85, 84, 88 | 0.02558 | 0.02556 | 0.02533 |
| tracking-only | constant | 14,000 | 3 | this study | 24 GB | 0.02512 (0.02509–0.02513) | 88, 87, 92 | 0.02504 | 0.02494 | 0.02503 |
| tracking-only | constant | 14,000 | 4 | this study | 24 GB | 0.02595 (0.02593–0.02597) | 69, 63, 62 | 0.02619 | 0.02607 | 0.02607 |
| single-network recovery | decaying | 14,000 | 0 | this study | 24 GB | 0.03236 (0.03232–0.03239) | 98, 98, 98 | 0.03319 | 0.03326 | 0.03294 |
| single-network recovery | decaying | 14,000 | 1 | this study | 24 GB | 0.03327 (0.03326–0.03328) | 99, 99, 99 | 0.03403 | 0.03340 | 0.03356 |
| single-network recovery | decaying | 14,000 | 2 | this study | 24 GB | 0.03414 (0.03412–0.03416) | 99, 99, 99 | 0.03477 | 0.03457 | 0.03449 |
| single-network recovery | decaying | 14,000 | 3 | this study | 24 GB | 0.03243 (0.03241–0.03244) | 98, 98, 98 | 0.03172 | 0.03240 | 0.03218 |
| single-network recovery | decaying | 14,000 | 4 | this study | 24 GB | 0.03330 (0.03328–0.03330) | 98, 98, 98 | 0.03387 | 0.03378 | 0.03365 |
| single-network recovery | constant | 14,000 | 0 | MoE-actor study's | 48 GB | 0.03190 (0.03189–0.03192) | 98, 98, 98 | 0.03189 | 0.03171 | 0.03184 |
| single-network recovery | constant | 14,000 | 1 | MoE-actor study's | 48 GB | 0.03210 (0.03204–0.03213) | 98, 98, 98 | 0.03215 | 0.03151 | 0.03192 |
| single-network recovery | constant | 14,000 | 2 | this study | 24 GB | 0.03245 (0.03239–0.03249) | 99, 99, 99 | 0.03205 | 0.03245 | 0.03231 |
| single-network recovery | constant | 14,000 | 3 | this study | 24 GB | 0.03193 (0.03192–0.03194) | 98, 98, 98 | 0.03281 | 0.03229 | 0.03234 |
| single-network recovery | constant | 14,000 | 4 | this study | 24 GB | 0.03085 (0.03083–0.03088) | 99, 99, 99 | 0.03126 | 0.03070 | 0.03093 |

Table 3 reads the three rules at 7,000 iterations on the last checkpoint, with the tracking cost per seed. Each seed
cell gives the constant schedule's value / the decaying schedule's value in metres and, in brackets, d. The values are
those of Table 2 (the decaying schedule's single-network recovery at seed 1 is its first training); "Seeds with d > 0"
counts the seeds at which d is positive. No rule was declared for the decaying schedule raising a value.

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d | Seeds with d > 0 | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking error, tracking-only | 0.02744 / 0.02703 (+0.00041) | 0.02732 / 0.02767 (-0.00035) | 0.02716 / 0.02836 (-0.00120) | 0.02763 / 0.02657 (+0.00106) | 0.02713 / 0.02634 (+0.00079) | +0.00014 | 3 | does not lower it |
| tracking error, single-network recovery | 0.03418 / 0.03494 (-0.00076) | 0.03576 / 0.03468 (+0.00108) | 0.03288 / 0.03555 (-0.00267) | 0.03529 / 0.03657 (-0.00128) | 0.03216 / 0.03619 (-0.00403) | -0.00153 | 1 | does not lower it |
| tracking cost of single-network recovery | 0.00674 / 0.00791 (-0.00117) | 0.00844 / 0.00702 (+0.00142) | 0.00572 / 0.00719 (-0.00147) | 0.00766 / 0.01000 (-0.00234) | 0.00503 / 0.00985 (-0.00482) | -0.00168 | 1 | does not lower it |

Table 4 reads the getting-up rule: R (mean of three sets, out of 100) with the constant schedule / the decaying
schedule at each seed, for single-network recovery.

| Length | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 7,000 | 98.0 / 98.0 | 98.0 / 98.0 | 99.0 / 98.0 | 98.0 / 99.0 | 99.0 / 98.0 | keeps getting up |
| 14,000 | 98.0 / 98.0 | 98.0 / 99.0 | 99.0 / 99.0 | 98.0 / 98.0 | 99.0 / 98.0 | keeps getting up |

Table 5 reads the training-length rule: the tracking cost of single-network recovery in metres at 7,000 / at 14,000
iterations at each seed, each against tracking-only of the same seed, length and schedule; the means over seeds 0 to 4;
r, the mean at 14,000 iterations divided by the mean at 7,000; and the number of seeds at which the cost is lower at
14,000 iterations. The costs at 14,000 iterations at seed 3 (constant schedule) and at seed 2 (decaying schedule) use
the two trainings that ran last.

| Schedule | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean cost 7,000 | Mean cost 14,000 | r | Cost lower at 14,000 | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant | 0.00674 / 0.00666 | 0.00844 / 0.00660 | 0.00572 / 0.00759 | 0.00766 / 0.00681 | 0.00503 / 0.00490 | 0.00672 | 0.00651 | 0.970 | 4 of 5 | is not |
| decaying | 0.00791 / 0.00713 | 0.00702 / 0.00801 | 0.00719 / 0.00837 | 0.01000 / 0.00721 | 0.00985 / 0.00794 | 0.00839 | 0.00773 | 0.921 | 3 of 5 | is not |

**Outcome: tracking error of tracking-only at 7,000 iterations.** The mean of d is +0.00014 m, below 0.001 m, with d
positive at 3 of 5 seeds (Table 3): the rule reads "does not lower it". No rule was declared for the decaying schedule
raising a value, and none is read. The outcome carries the caveat below: the kind of card and its host are not
separated from the schedule.

**Outcome: tracking error of single-network recovery at 7,000 iterations.** The mean of d is -0.00153 m, below 0.001
m, with d positive at 1 of 5 seeds (Table 3): "does not lower it", with the same caveat. The decaying schedule's
trainings at seeds 0 and 1 ran on 48 GB cards and those at seeds 2 to 4 on 24 GB cards, and every constant-schedule
training at 7,000 iterations on 48 GB cards (Table 7).

**Outcome: tracking cost of single-network recovery at 7,000 iterations.** The mean of d is -0.00168 m, with d
positive at 1 of 5 seeds (Table 3): "does not lower it", with the same caveat.

**Outcome: training length.** With the constant schedule r is 0.970 and the tracking cost is lower at 14,000 iterations
at 4 of 5 seeds; with the decaying schedule r is 0.921 and the cost is lower at 3 of 5 seeds (Table 5). Both values of r
are above 0.8: the rule reads "is not" for both schedules. No rule compares the two values of r, and the MoE-actor
study's outcome on two seeds stays as that page records it. The outcome is given with two statements. First, the two
tracking-only trainings that complete the five seeds were trained after the other 26 had been read (Declaration, Changes
to the declaration). Second, the caveat on the cards applies to the two lengths as follows: both terms of every tracking
cost come from one kind of card, but between the two lengths the kind differs. With the constant schedule the costs at
7,000 iterations come from 48 GB cards at every seed and those at 14,000 iterations from 24 GB cards at seeds 2 to 4;
with the decaying schedule the costs at 7,000 iterations come from 48 GB cards at seeds 0 and 1 and those at 14,000
iterations from 24 GB cards at every seed (Table 1). The training length is not separated from the kind of card and its
host at seeds 2 to 4 with the constant schedule and at seeds 0 and 1 with the decaying schedule; at the other seeds both
lengths ran on one kind of card.

**Outcome: getting up.** At every seed, at 7,000 and at 14,000 iterations, the decaying schedule's R is at least the
constant schedule's R minus 5 (Table 4); the smallest difference (decaying minus constant) is -1. The rule therefore
reads "keeps getting up" at both lengths, with the same caveat.

**The caveat on every outcome.** The first 100 iterations of one condition and seed trained on both kinds of card were
compared as the change to the declaration asks. Table 6 gives the comparison of the logged values (every column of the
training log except the two timing columns, 31 columns) at iteration 100, the first logged line, for the first training
of single-network recovery with the decaying schedule at seed 1 (48 GB card) against its second and third (24 GB
cards), with three pairs on one kind of card. The relative difference of a column is the absolute difference of the two
values divided by the larger absolute value (0 where both are 0); the median and the largest are over the 31 columns.
Two values are equal to three significant digits when they have the same digits in scientific notation with two
decimals.

| Pair | Columns equal at 100 | Equal to three significant digits | Relative difference at 100: median / largest | At 200: median / largest |
| --- | --- | --- | --- | --- |
| first (48 GB) against second (24 GB) | 8 of 31 | 13 of 31 | 0.00225 / 0.286 | 0.00537 / 0.385 |
| first (48 GB) against third (24 GB) | 8 of 31 | 15 of 31 | 0.00174 / 0.231 | 0.00598 / 0.991 |
| second against third (both 24 GB) | 8 of 31 | 13 of 31 | 0.00309 / 0.204 | 0.00469 / 0.988 |
| constant schedule, seed 0, MoE-actor against world-model study's (both 48 GB) | 9 of 31 | 15 of 31 | 0.00139 / 0.715 | 0.00659 / 0.813 |
| constant schedule, seed 1, MoE-actor against world-model study's (both 48 GB) | 8 of 31 | 14 of 31 | 0.00176 / 0.436 | 0.00695 / 0.914 |

The log has one line every 100 iterations and no finer values are stored, so the check as declared could not compare
anything earlier than iteration 100. In that line two trainings with identical arguments on one kind of card already
differ (8 or 9 of 31 columns equal, 13 to 15 equal to three significant digits, three pairs), so the declaration's
premise did not hold. The logged values across the two kinds of card do not agree, and every outcome above carries the
caveat that the kind of card and its host are not separated from the schedule. As description: at iteration
100 neither the median nor the largest relative difference of the two pairs across the kinds lies outside the range of
the three pairs on one kind (medians 0.00225 and 0.00174 against 0.00139 to 0.00309; largest 0.286 and 0.231 against
0.204 to 0.715). So at iteration 100 the check shows no difference between the kinds of card that two trainings on one
kind do not show. At iteration 200 the medians are within the range of the three same-kind pairs (0.00469 to 0.00695),
and the largest relative differences are 0.385 and 0.991 across the kinds against 0.813 to 0.988 on one kind. The two
kinds of card are not shown to be equivalent.

Table 7 gives what the caveat covers at 7,000 iterations: the mean of d (metres) over seeds 0 and 1, where the
decaying schedule ran on 48 GB cards, and over seeds 2 to 4, where it ran on 24 GB cards. Every constant-schedule
training at 7,000 iterations ran on 48 GB cards.

| Quantity | Mean of d, seeds 0 and 1 | Mean of d, seeds 2 to 4 |
| --- | --- | --- |
| tracking error, tracking-only | +0.00003 | +0.00022 |
| tracking error, single-network recovery | +0.00016 | -0.00266 |
| tracking cost of single-network recovery | +0.00013 | -0.00288 |

The only condition and seed trained on both kinds of card is single-network recovery with the decaying schedule at
seed 1: 0.03468 m on a 48 GB card, and 0.03511 and 0.03423 m on 24 GB cards. The seed split in Table 7 and the three
trainings at seed 1 are what the caveat covers; neither says which of the kind of card, the host or the seeds accounts
for it.

**Exploratory.** The sensitivity reading replaces each condition's tracking error at a seed by the mean over its
completed trainings with identical arguments (single-network recovery at 7,000 iterations: three at seed 1 with either
schedule, and three at seed 0 with the constant schedule, the pair study's and the world-model study's included). The
supplementary reading replaces the tracking error by the supplementary value, the mean of the errors at the last
checkpoint and the two checkpoints before it. Both are exploratory, and the supplementary reading is not read for
getting up. On the sensitivity reading the getting-up rule also reads "keeps getting up" at both lengths (R with the
constant / the decaying schedule at 7,000 iterations: 98.7 / 98.0, 98.0 / 98.3, 99.0 / 98.0, 98.0 / 99.0 and 99.0 / 98.0
at seeds 0 to 4; at 14,000 iterations as in Table 4). The training-length rule also reads "is not" for both schedules on
both readings: on the sensitivity reading r is 0.999 with the constant schedule (cost lower at 14,000 iterations at 4 of
5 seeds) and 0.921 with the decaying schedule (3 of 5 seeds); on the supplementary reading r is 0.995 (2 of 5 seeds) and
0.911 (3 of 5 seeds). Table 8 gives d per seed (metres) for the rules at 7,000 iterations, the mean and the seeds with d
> 0; all six readings give "does not lower it".

| Reading | Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d | Seeds with d > 0 | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sensitivity | tracking error, tracking-only | +0.00041 | -0.00035 | -0.00120 | +0.00106 | +0.00079 | +0.00014 | 3 | does not lower it |
| sensitivity | tracking error, single-network recovery | -0.00070 | +0.00005 | -0.00267 | -0.00128 | -0.00403 | -0.00172 | 1 | does not lower it |
| sensitivity | tracking cost | -0.00111 | +0.00040 | -0.00147 | -0.00234 | -0.00482 | -0.00187 | 1 | does not lower it |
| supplementary | tracking error, tracking-only | +0.00061 | +0.00027 | -0.00042 | +0.00128 | +0.00056 | +0.00046 | 4 | does not lower it |
| supplementary | tracking error, single-network recovery | -0.00225 | +0.00058 | -0.00307 | -0.00151 | -0.00327 | -0.00190 | 1 | does not lower it |
| supplementary | tracking cost | -0.00286 | +0.00031 | -0.00265 | -0.00279 | -0.00383 | -0.00236 | 1 | does not lower it |

**Exploratory.** The supplementary reading was added for the constant schedule, whose rate is the same at the three
checkpoints it averages; with the decaying schedule at 7,000 iterations the rate at those checkpoints is 0.335, 0.309
and 0.300 of its start.

**Without a rule.** For single-network recovery at 7,000 iterations the tracking error at the last checkpoint minus that
1,000 iterations before it is -0.00224 to +0.00092 m over the 7 decaying-schedule trainings (mean -0.00084 m, negative
in 5) and -0.00080 to +0.00042 m over the 5 constant-schedule trainings of the MoE-actor study (mean -0.00031 m,
negative in 4).

**Without a rule.** Before the two last trainings ran, the first version of this page gave the ratio over the four seeds
that then had both costs: 0.993 for the constant schedule (seeds 0, 1, 2 and 4; cost lower at 14,000 iterations at 3 of
4 seeds) and 0.871 for the decaying schedule (seeds 0, 1, 3 and 4; 3 of 4 seeds). On the sensitivity reading these
ratios are 1.032 and 0.871, on the supplementary reading 0.985 and 0.871. They are description over two different sets
of seeds, not the declared rule, and Table 5 replaces them.

**Without a rule.** Arithmetic on the declared training-length rule that the first version of this page gave before the
two last trainings ran, and what the two then read. With the constant schedule, r would be above 0.8 unless the tracking
cost at seed 3 were below 0.0011 m, that is, unless tracking-only at 14,000 iterations and seed 3 had a tracking error
above 0.0308 m, and r would be 0.5 or less only with a cost below -0.0090 m, a tracking error above 0.0409 m. The four
such trainings that existed read 0.02486 to 0.02595 m, a range that would give r of 0.945 to 0.977. The training read
0.02512 m, inside that range, and r is 0.970. With the decaying schedule, r would be above 0.8 unless the tracking cost
at seed 2 were below 0.0033 m, a tracking error of tracking-only above 0.0309 m, and 0.5 or less only with a cost below
-0.0093 m, a tracking error above 0.0434 m. The four that existed read 0.02522 to 0.02536 m, a range that would give r
of 0.931 to 0.934. The training read 0.02577 m, 0.00041 m above the largest of the four, and r is 0.921.

**Without a rule.** Table 9 reads the repeated trainings of single-network recovery at seed 1 and 7,000 iterations:
the tracking error over the 34 commanded clips at the last checkpoint in metres, and the largest minus the smallest.
The three constant-schedule trainings come from three code revisions and one of them (the pair study's) ran at a 350 W
power limit (all three have identical arguments except that the pair study's stored a checkpoint every 100 iterations);
the three decaying-schedule trainings come from one revision. One seed trained three times cannot decide whether a
schedule changes how far repeated trainings differ.

| Schedule | Trainings: tracking error (m) | Largest minus smallest (m) |
| --- | --- | --- |
| decaying | first 0.03468; second 0.03511; third 0.03423 | 0.00088 |
| constant | MoE-actor 0.03576; pair study's 0.03576; world-model study's 0.03265 | 0.00311 |

**Without a rule.** Table 10 reads each condition: the number of trainings and the mean and standard deviation
(divisor n - 1) of the tracking error over the 34 commanded clips at the last checkpoint, in metres, over every
completed training of the cell, the pair study's and the world-model study's included.

| Condition | Schedule | Length | Trainings | Mean (m) | Standard deviation (m) |
| --- | --- | --- | --- | --- | --- |
| tracking-only | constant | 7,000 | 5 | 0.02734 | 0.00021 |
| tracking-only | decaying | 7,000 | 5 | 0.02719 | 0.00083 |
| tracking-only | constant | 14,000 | 5 | 0.02533 | 0.00042 |
| tracking-only | decaying | 14,000 | 5 | 0.02537 | 0.00023 |
| single-network recovery | constant | 7,000 | 9 | 0.03414 | 0.00134 |
| single-network recovery | decaying | 7,000 | 7 | 0.03532 | 0.00083 |
| single-network recovery | constant | 14,000 | 5 | 0.03185 | 0.00060 |
| single-network recovery | decaying | 14,000 | 5 | 0.03310 | 0.00073 |

**Without a rule.** Table 11 reads the range over the last three checkpoints of each training of single-network
recovery, in metres, as the median and the largest over the trainings of each cell.

| Schedule | Length | Trainings | Median (m) | Largest (m) |
| --- | --- | --- | --- | --- |
| decaying | 7,000 | 7 | 0.0013 | 0.0022 |
| constant | 7,000 | 9 | 0.0006 | 0.0013 |
| decaying | 14,000 | 5 | 0.0007 | 0.0009 |
| constant | 14,000 | 5 | 0.0006 | 0.0009 |

**Without a rule.** Table 12 gives d between the schedules at 14,000 iterations, in metres, for which no rule was
declared. For the tracking error of single-network recovery and for its tracking cost d is positive at 0 of 5 seeds; for
the tracking error of tracking-only it is positive at 3 of 5. At seeds 2 to 4 both schedules ran on 24 GB cards; at
seeds 0 and 1 the constant schedule ran on 48 GB cards and the decaying schedule on 24 GB cards.

| Quantity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean of d |
| --- | --- | --- | --- | --- | --- | --- |
| tracking error, single-network recovery | -0.00046 | -0.00117 | -0.00169 | -0.00050 | -0.00245 | -0.00125 |
| tracking error, tracking-only | +0.00001 | +0.00024 | -0.00091 | -0.00010 | +0.00059 | -0.00003 |
| tracking cost of single-network recovery | -0.00047 | -0.00141 | -0.00078 | -0.00040 | -0.00304 | -0.00122 |

**What the results do not show.**

- **Cause.** The decaying schedule changes the two schedule options and no other argument. At 7,000 iterations its
  trainings at seeds 2 to 4 ran on the other kind of card, in the other host machine, than the constant-schedule
  trainings they are compared with, so there the schedule is not separated from the kind of card and its host (Tables
  6 and 7).
- **Training length.** The rule reads "is not" for both schedules, with two qualifications. Two of the trainings that
  the rule reads, tracking-only at 14,000 iterations with the decaying schedule at seed 2 and with the constant schedule
  at seed 3, were made after the other 26 trainings had been read and after the first version of this page had given the
  tracking error each would need for each outcome. And the kind of card differs between the two lengths, at seeds 2 to 4
  with the constant schedule and at seeds 0 and 1 with the decaying schedule. No rule compares the two schedules' r
  (0.970 and 0.921), and the tracking cost at one seed changes by -0.0028 to +0.0019 m from 7,000 to 14,000 iterations
  (Table 5).
- **Sign.** The values of d at 7,000 iterations are described by their mean and the number of seeds with d > 0; no
  rule was declared for the decaying schedule raising a value.
- **Repeated trainings.** Three trainings at one seed per schedule cannot tell whether a schedule changes how far
  repeated trainings differ; the constant schedule's three trainings come from three code revisions.
- **Checkpoints.** The tracking error of one training moves between checkpoints (Table 2), by up to 0.00224 m between
  the last checkpoint and the one 1,000 iterations before it.
- **Columns not tabulated.** J, F, the clips completed, the excluded clips and the ends in get-up windows were
  computed for each reading and no rule of this study reads them.
- **Simulation only.** The rollouts are kinematic readings of simulated trials in MuJoCo Warp; no hardware was used.

