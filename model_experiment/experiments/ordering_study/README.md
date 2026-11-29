# PatchTST ordering study (re-measurement)

Measures whether **grouping trials by their data parameter** reduces end-to-end
HPO wall-clock, on the 10 GB synthetic dataset, at 1/2/4 nodes and 1/2/4 data
groups.

Each Slurm submission runs **all arms in one allocation**, so they see the same
nodes and the same GPUs:

| Arm | Flags | Meaning |
|---|---|---|
| `baseline` | *(none)* | original PatchTST: every trial loads and preprocesses the CSV itself |
| `ordered` | `--use_shm --use_ordered_search` | shared cache + dispatch grouped by `freq` |
| `shm_only` *(optional)* | `--use_shm` | shared cache, random dispatch |

All arms receive the same `--seed`.

### Read the default comparison correctly

With `baseline` carrying no shared cache, `baseline` vs `ordered` measures the
**combined** effect of shared caching and grouped dispatch. It does **not**
isolate the benefit of trial grouping — shared caching alone accounts for most
of the difference at these dataset sizes.

If the preliminary result needs to attribute anything to *grouping specifically*,
run the three-arm form:

```bash
ARMS="baseline shm_only ordered" ./submit_all.sh
```

`shm_only` vs `ordered` is then the clean grouping comparison (caching held
constant), and `collect_results.py` reports the decomposition. The extra arm adds
~50% to each job's runtime.

## Two corrections versus the original runs

**1. The arms now evaluate identical trials.** Previously the Ray Tune sampler
was unseeded, so the ordered and unordered runs drew different hyperparameters
and their wall-clocks were not comparable. A new `--seed` flag seeds *both*
search algorithms. Verified: at seed 1234 with the PatchTST space, both arms
produce the **same 40-trial multiset** in different orders.

**2. Trials now exceed concurrency.** The original ordering runs used
`trials == concurrency` (4 trials at 4 concurrent, 8 at 8, 16 at 16). That is a
single dispatch wave: every trial starts at once and ordering has almost nothing
to act on. This is likely a larger cause of the null result than the differing
trials. The default here is **40 trials at any concurrency**, giving 10/5/2.5
waves at 4/8/16 concurrent.

Set `TRIALS_MODE=reproduce` to restore the original single-wave setup. Doing so
for one cell is worthwhile: it should reproduce the null result and thereby
demonstrate *why* the design changed.

## Files

| File | Role |
|---|---|
| `submit_all.sh` | submits the matrix; one job per (groups, nodes, rep) |
| `sbatch_ordering.sh` | one allocation: brings up Ray, runs both arms, tears down |
| `launch_workers.sh` | joins non-head nodes to the Ray cluster |
| `run_pair.sh` | runs the matched pair, resets the cache between arms |
| `reset_cache.py` | kills the `PatchTST_DataCache` actor so each arm starts cold |
| `verify_pair.py` | asserts the pair is comparable; measures grouping quality |
| `collect_results.py` | aggregates all cells into one table |
| `sbatch_ordering_bounded.sh` | bounded-cache variant (see below) |

Search spaces live in `configs/patchtst_gluonts_experiment/ordering_g{1,2,4}_tune_config.json`.
They differ only in the `freq` value list, which is the sole field of the cache
key that varies:

| Config | `freq` values | Data groups | Combinations |
|---|---|---|---|
| `ordering_g1` | `min` | 1 | 32 |
| `ordering_g2` | `min`, `h` | 2 | 64 |
| `ordering_g4` | `min`, `5min`, `15min`, `h` | 4 | 128 |

`g1` is the null control: with one group, ordering is a no-op and any measured
difference is noise. Report it — it calibrates the effect sizes at `g2` and `g4`.

## Running

The default is **3 sets**, one per node count, pairing nodes with data groups:

| Set | Nodes | Concurrency | Data groups |
|---|---|---|---|
| 1 | 1 | 4 | 1 |
| 2 | 2 | 8 | 2 |
| 3 | 4 | 16 | 4 |

```bash
cd model_experiment/experiments/ordering_study

DRY_RUN=1 ./submit_all.sh                      # preview the 3 jobs
DATA=dataset/synthetic_traffic_10gb.csv \
  REPS=2 ./submit_all.sh                       # 3 sets x 2 reps = 6 jobs

python collect_results.py --root results-ordering
```

**The default pairing varies two factors at once.** Nodes and data groups move
together, so a difference between sets cannot be attributed to grouping rather
than to concurrency. That is defensible for a preliminary demonstration, but if
the claim is about trial grouping, add a series holding one factor fixed:

```bash
SETS="1:1 1:2 1:4" ./submit_all.sh    # nodes fixed, groups vary  <- grouping effect
SETS="1:4 2:4 4:4" ./submit_all.sh    # groups fixed, nodes vary  <- scaling effect
```

One seed per repetition (`BASE_SEED + rep`): both arms within a job share it, so
they are matched; different reps draw different trials, so the repetitions are
genuine replicates rather than reruns of one draw.

Results land in
`results-ordering/g<G>/n<N>_c<C>/seed<S>_rep<R>/{baseline,ordered}.csv` alongside
`summary_*.csv` and `verification.txt`.

### Bounded cache

`DataCacheActor` is unbounded by default, so both arms parse each data group
once and dispatch order cannot change the load count. `sbatch_ordering_bounded.sh`
caps the cache with an LRU (`DATA_CACHE_MAX_ENTRIES`) and runs `shm_only` vs.
`ordered` (32 trials, 4 groups, `bounded_model_config.json`), with the unbounded
run as the control. Submit both conditions per node count (`-N 1|2|4`):

```bash
for cap in 0 1; do   # 0 = unbounded control, 1 = one resident dataset
  sbatch -N 1 -J pt-ord-cap$cap \
    --export=ALL,DATA=$DATA,CONDA_ENV=$ENV,STUDY_DIR=$PWD,CACHE_MAX_ENTRIES=$cap \
    sbatch_ordering_bounded.sh
done
```

`MODEL=dlinear_gluonts|tide_gluonts|timesfm|chronos2` runs the same experiment
for other models with their `configs/<model>_experiment/ordering_g4_tune_config.json`.
Results land in `results-ordering-{unbounded,bounded1}/`. The job log ends with
the CSV-parse count per arm.

## Verification

`run_pair.sh` calls `verify_pair.py` automatically and it exits non-zero on
failure. It checks:

1. **Trial-set equivalence** — identical config multisets. If this fails the
   pair is not comparable; discard it.
2. **Cache coldness** — each arm's first trial recorded `ray_cache_hit == 0`.
   Both arms share one Ray cluster, so without the reset the second arm would
   read the first arm's cache and report fabricated load times.
3. **Grouping quality** — group transitions in dispatch order (ideal:
   `n_groups - 1`), plus peak and time-weighted mean distinct groups running
   concurrently, reconstructed from per-trial intervals.
4. **Outcome** — load/train time comparison.

Check 3 is the important one for the paper. It measures the *mechanism* rather
than the outcome, so it distinguishes "ordering did not engage" from "ordering
engaged but did not pay off" — a distinction the original results cannot make.

## Confounds handled, and one that is not

**Handled — cache contamination.** The dataset cache actor is killed before each
arm, and coldness is asserted afterwards rather than assumed.

**Handled — OS page cache.** Whichever arm runs first leaves the 10 GB CSV in the
page cache, advantaging every later arm. `run_pair.sh` rotates arm order by
repetition, so averaging over a full cycle balances it. **Use a `REPS` that is a
multiple of the arm count** (2 or 4 for two arms; 3 or 6 for three).
`submit_all.sh` warns when it is not.

This confound matters more now that `baseline` has no shared cache: it reloads
the CSV on *every* trial, so it is the arm most sensitive to page-cache state.

**Not handled — object-store location.** Ray places its object store in
`/dev/shm` when free space allows, otherwise on node-local disk, and that changes
what `ray_get_time_s` means. `sbatch_ordering.sh` logs `df -h /dev/shm` and
`MemTotal` at job start; check the first such line before trusting cross-node
comparisons.

## What to expect

Ordering bounds the number of dataset materializations resident at once. With
`G` groups at concurrency `C`, random dispatch keeps roughly `min(G, C)` groups
live; grouped dispatch keeps 1, apart from wave boundaries. The benefit should
therefore **grow with `G`** and be **zero at `G = 1`**.

If the `g4` set shows no benefit while check 3 confirms transitions fell to 3,
then ordering engaged and did not pay off at this scale — a real, reportable
negative result. If transitions stayed high, ordering did not engage and the run
is a configuration problem, not a finding.

Expect `baseline` vs `ordered` to show a large win driven mostly by caching. Do
not attribute that win to grouping without the `shm_only` arm.
