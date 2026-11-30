# Piano-Fingering-Recognition-with-MADE-SVM

The pipeline classifies the finger used for each piano note from time-aligned MIDI events and hand landmarks. It combines geometric, kinematic, and musical features, then uses Multi-strategy Adaptive Differential Evolution (MADE) to select the parameters of a Gaussian-kernel support vector machine (SVM).

## Model construction

Each event uses a fixed-length motion window centered on the MIDI note onset. Each hand is represented by 21 three-dimensional landmarks. Coordinates are centered at the wrist and divided by the wrist-to-middle-finger metacarpophalangeal distance. Up to two consecutive missing frames are interpolated between valid frames. The feature extractor excludes events that lack valid MIDI alignment or a complete motion window.

| Feature group | Inputs |
| --- | --- |
| Geometry (`G`) | Joint bend angles and Euclidean distances between fingertips and between each fingertip and the palm. |
| Kinematics (`K`) | Landmark velocities and accelerations computed using recorded frame timestamps. |
| Musical semantics (`S`) | Position on the 88-key keyboard, key-press duration, MIDI pitch, one-hot hand indicators, and absolute key span from the preceding note. |

The model standardizes each feature column using the training mean and standard deviation, concatenates `G`, `K`, and `S`, then applies principal component analysis (PCA) with **95% cumulative explained variance**. Within cross-validation, each fold fits its own scaler and PCA on its training partition. The final model fits these transforms on the training partition and applies them to the validation and test partitions. The recording holdout keeps each recording in a single partition, and the performer holdout likewise keeps each performer in a single partition.

The Gaussian kernel is $K(x,x')=\exp(-\gamma\lVert x-x'\rVert_2^2)$. MADE minimizes the mean classification error across five recording-grouped validation folds in the training partition. Each fold contributes equally to the objective.

| MADE-SVM setting | Value |
| --- | --- |
| Search coordinates | $\log_2 C$ and $\log_2 \gamma$ |
| Search bounds | $\log_2 C \in [-5,15]$ and $\log_2 \gamma \in [-15,3]$ |
| Population size | 50 |
| Maximum number of generations | 100 |
| Grouped cross-validation folds | 5 |
| Fitness evaluations per run | 5,050, including the 50 initial candidates |
| Independent runs | 5 |

## MADE optimizer

MADE starts from a uniformly sampled population. At generation $g$, the parabolic factor $\rho_g=(1-g/T)^2$ sets the maximum scale increment above $F_{\min}$. Individuals at or below the median objective value use $F=F_{\min}+\rho_g(F_{\max}-F_{\min})\beta$ with $\beta$ drawn uniformly from $[0,1]$. The other individuals use the same formula with $\beta=1$. Mutation uses either a random base or the current best individual as the base, with distinct difference donors drawn from the population.

The optimizer tracks the mean positive improvement for each strategy over the last five generations, counting unsuccessful trials as zero. If $R_1$ and $R_2$ are the strategy rewards and $D$ is the mean distance to the population centroid divided by the search space diameter, the joint payoff is $A=R_1-R_2+\lambda\max(0,D_{\mathrm{target}}-D)$. The random-base strategy probability is $p=\mathrm{clip}((1+\exp(-A/\tau))^{-1},p_{\min},1-p_{\min})$. The best-base strategy uses probability $1-p$.

Each crossover probability is drawn from a normal distribution centered on the crossover memory and clipped to $[0,1]$. Binomial crossover forces at least one mutant coordinate into each trial. MADE projects out-of-bounds coordinates onto the search bounds and accepts trials whose objective value is no greater than their parent's. The memory update uses the Lehmer mean of crossover probabilities from strictly improving trials.

| Optimizer setting | Value |
| --- | --- |
| Minimum and maximum scale factors | 0.4 and 1.0 |
| Initial crossover memory and learning rate | 0.5 and 0.5 |
| Crossover sampling standard deviation | 0.05 |
| Dispersion feedback coefficient $\lambda$ | 0.10 |
| Entropy regularization coefficient $\tau$ | 0.10 |
| Target dispersion $D_{\mathrm{target}}$ | 0.10 |
| Minimum strategy probability $p_{\min}$ | 0.10 |
| Strategy reward window | 5 generations |

## Experiment settings and metrics

The classification runner reports accuracy, macro precision, macro recall, and macro F1 on the held-out events. It computes each macro metric as an unweighted mean across finger classes and uses zero for a class metric with a zero denominator. Summary tables report the mean and sample standard deviation across runs. The `--ablations` option evaluates the feature groups individually and in combination, as well as the parabolic scaling, crossover memory, multi-strategy mutation, and strategy probability variants.

The CEC2022 runner uses all 12 benchmark functions at dimension **10**, with search bounds **$[-100,100]^{10}$** and **100,000 objective evaluations per run**. Each function and algorithm uses 30 independent runs with seed IDs **0–29**. It calculates error as the best objective value minus the known optimum and records checkpoints at 25,000, 50,000, 75,000, and 100,000 evaluations. The aggregate output includes final error summaries, F6 convergence, and two-sided Welch comparisons between MADE and L-SHADE with Holm adjustment across the function family.

| CEC2022 optimizer | Configuration |
| --- | --- |
| MADE | Population 50 and 1,999 generations. |
| DE | Population 100, scale factor 0.5, and crossover probability 0.9. |
| SHADE | Population 100, memory size 100, elite fraction drawn from $U(2/N,0.2)$, and archive capacity multiplier 1.0. |
| L-SHADE | Population reduces linearly from 180 to 4, with memory size 6, elite fraction 0.11, and archive capacity multiplier 2.6. |

SHADE and L-SHADE initialize scaling and crossover memories to 0.5. Scaling uses a Cauchy sampling scale of 0.1, and crossover uses a normal sampling standard deviation of 0.1.

When supplied with event-level teaching references, the runner evaluates feedback for the full MADE-SVM configuration on the recording holdout using the first selected seed. The feedback stage compares the predicted finger with the set of acceptable fingers, flags low-confidence events for manual review, and gives practice suggestions for detected fingering errors. Evaluation uses the reference labels to calculate detection accuracy, precision, recall, and F1, and uses teacher ratings to calculate the recommendation approval rate.

## Running the package

Use Python 3.12 with NumPy, SciPy, scikit-learn, Matplotlib, and threadpoolctl. The reference workstation profile in `settings.py` lists an Intel Xeon Platinum 8255C, an NVIDIA GeForce RTX 3080, and 32 GB of memory. The numerical optimizer and SVM run on the CPU.

```bash
python -m pip install numpy scipy scikit-learn matplotlib threadpoolctl
python W231_Python_Source.zip sources
```

The `sources` command lists the public data locations and input fields. The recognition command reads `note_events.csv` and either `hand_landmarks.csv.gz` or `hand_landmarks.csv` from the input directory. Notes and landmarks must use the same clock in seconds and the same recording identifiers. The following commands prepare and analyze the PianoVAM v1.2 recording subset.

```bash
python W231_Python_Source.zip pianovam-fetch pianovam_raw
python W231_Python_Source.zip pianovam-prepare pianovam_raw piano_events
python W231_Python_Source.zip recognize piano_events recognition_runs --ablations
```

Use `--protocols performer` with an input that provides performer partitions. For teaching evaluation with the recording holdout, pass an event-level CSV using `--reference-file`. The recognition runner writes `training_log.jsonl`, run settings, fold assignments, per-run metrics, confusion counts, note predictions, and performance plots to a new dataset-specific output folder.

Pass the CEC2022 parameter archive listed by `sources` to the benchmark command.

```bash
python W231_Python_Source.zip benchmark --parameters Python-CEC2022.zip --output benchmark_runs/trials.csv --summary-directory benchmark_runs/summary
```

## Source files

| File | Purpose |
| --- | --- |
| `__main__.py` | Provides the command-line entry point for data preparation, classification, benchmarking, and workflow plotting. |
| `benchmark.py` | Implements MADE, DE, SHADE, L-SHADE, and the MADE strategy variants used for ablation. |
| `cec2022.py` | Evaluates the 12 CEC2022 functions from their shift, rotation, and shuffle parameters. |
| `fetch_pianovam_prefix.py` | Fetches the pinned PianoVAM files used by the recording-subset adapter. |
| `metrics.py` | Provides CSV table writing and Holm multiple-testing adjustment. |
| `motion.py` | Validates note and landmark inputs and extracts aligned geometric, kinematic, and musical features. |
| `pianovam_subset.py` | Converts PianoVAM annotations and hand-landmark tracks into the recognition input schema. |
| `recognition.py` | Fits grouped SVM models and computes classification, ablation, and teaching-feedback metrics. |
| `run_cec.py` | Runs the CEC2022 experiments and exports per-seed checkpoints, summaries, comparisons, and convergence plots. |
| `runlog.py` | Writes timestamped JSON Lines records with run settings, software versions, hardware details, and progress. |
| `settings.py` | Defines model parameters, evaluation budgets, seed sequences, hardware settings, and external data locations. |
| `workflow_figure.py` | Renders a flowchart of the MADE optimization procedure. |
