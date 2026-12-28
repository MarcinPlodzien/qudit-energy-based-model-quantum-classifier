# Reproducing the experiments

## Choose a starting point

The [README](../README.md) gives the offline commands. Use Python 3.13 with [requirements.txt](../requirements.txt) for training. The archived runs used Python 3.13.5 on Linux CPUs. The runner sets the local import path, CPU backend, BLAS thread counts and the precision for each child process. The [vendored Quimera.jax modules](../vendor/README.md) are pinned to the source used in the experiments. The default configuration uses NumPy for ground-state preparation in the dimension sweep. No compiler is needed for that configuration.

Run `python reproduce.py check` in an unchanged checkout. It checks [data digests](../CHECKSUMS.sha256), the run manifest, class predictions and paired counts on both test sets. The optional checkpoint ZIP is checked separately. `python reproduce.py two-qudit-check` does the same for the two-qudit runs of Sec. IV. For retraining or recomputing tables, use a second checkout or a copy. The evaluation commands rewrite their summary files. Timings, compressed bytes and roundoff can differ on other machines. Keep Python assertions enabled.

| Goal | Commands after installation | Inputs |
|---|---|---|
| Understand the derivative | `python reproduce.py demo` | NumPy |
| Redraw the paper figures and shot curve | `python reproduce.py figures` | NumPy, Matplotlib, tracked data |
| Print Table I | `python scripts/readout_comparison.py` | Tracked data |
| Print the numbers behind Sec. IV | `python reproduce.py two-qudit-check` | NumPy, tracked data |
| Test the model and identities | `python reproduce.py test` and `python reproduce.py formulas` | Full environment |
| Recover both decisions from trained operators | `python reproduce.py verify-trained` | Original image splits and all 90 checkpoints |
| Rerun training | Commands below | Original image splits and CPU time |

One test loads the original MNIST seed-zero classifier. It skips automatically when its checkpoint or images are absent. The other tests use generated inputs. All output paths below are relative to the repository root.

## Data

```bash
python reproduce.py data
python scripts/prepare_datasets.py --check-only
```

The first command requires network access. It caches the source files in `data/raw/` and creates `data/mnist.npz` and `data/fashion_mnist.npz`. The second command also works with previously prepared local files. The expected keys in each archive are `train_images`, `train_classes`, `test_images` and `test_classes`. The offline check hashes their decoded values in this order as unsigned bytes, so equality includes the example ordering.

Use the first 20,000 training examples and all 10,000 test examples of each standard split. Flatten each image in row-major order, divide by 255, then subtract the training mean image. Frequencies, means and the initialization scale use training data only. The single-qudit runs prepare the images and their mean in single precision, also where the linear algebra is in double precision. The two-qudit runs use the same loader with double-precision images. The original reference checkpoints include an initial diagnostic on the first 2,000 test images. [check_results.py](../scripts/check_results.py) verifies this subset with NumPy and scores the remaining 8,000. It preserves the original predictions on the first subset and reports near ties in `checks.csv`. The plotted accuracies and confusion matrices use all 10,000 labels.

## Optional checkpoint archive

The trained operators (checkpoints) and the image data are not part of the repository. The images are obtained with `python reproduce.py data`. The checkpoints are available from the author on request: one ZIP with the 90 single-qudit runs, and the model files of the two-qudit runs, which belong in `experiments/two_qudits/results/halves/` and `experiments/two_qudits/results/pairs/`. Everything that the offline commands check, i.e., labels, predictions, training records and summary tables, is tracked in the repository.

In a fresh checkout, place `qudit-classifier-checkpoints.zip` one directory above the repository. The following commands verify its 90 members against [the manifest](../results/run_manifest.csv), unpack them in their original relative locations and recompute the decisions. Extract only into a copy without local training outputs at those paths.

```bash
python scripts/package_results.py ../qudit-classifier-checkpoints.zip
python -m zipfile -e ../qudit-classifier-checkpoints.zip .
python reproduce.py check
python reproduce.py verify-trained
```

The archive contains trained parameters, run settings and diagnostic arrays. The original image datasets and the individual descent trajectories are separate inputs. `verify-trained` uses the tracked descent summary for Figure 5. The landscape command below regenerates the trajectories. To prepare a new archive after all training and evaluation tasks finish, run `python scripts/package_results.py --create ../new-checkpoints.zip` in the working copy. This command rewrites the manifest, compact predictions and histories. The release digest list describes the original files.

## Training runs and dependencies

The following order covers the full set from a fresh checkout with data prepared. Each command launches its runs sequentially. The 32- and 64-level calculations can take much longer than the small examples. Test a short run first. Completed training files are reused by the runner. To repeat a particular setting with new parameters, give the individual training script a fresh output directory.

```bash
python reproduce.py reference
python reproduce.py fashion64
python reproduce.py gradients
python reproduce.py sweep
python reproduce.py shots
python reproduce.py fixed-batch
python reproduce.py landscape
python reproduce.py figures
```

| Group | Runs | Settings and code |
|---|---:|---|
| `reference` | 40 | Both datasets, both objectives, dimensions 2, 3, 4, 6, 8, 16, 32, 64. Seed 0 everywhere and seeds 1 and 2 at eight levels. [Original trainer](../scripts/train_classifier.py) |
| `fashion64` | 4 | Fashion-MNIST at 64 levels, both objectives, seeds 1 and 2. Pool with reference seed 0 for the [paired comparison](../experiments/fashion64/paired.csv). |
| `gradients` | 8 | Both datasets, eight levels, seed 0, four sources of the energy-loss gradient. [Matched trainer](../experiments/gradients/train.py) |
| `sweep` | 16 additional | Both datasets at 2, 3, 4, 6, 16 and 32 levels with seed 0 and at 8 levels with seeds 1 and 2. The 18-model curve reuses the two exact eight-level seed-zero models above. [Sweep trainer](../experiments/gradients/sweep/train_born.py) |
| `shots` | 22 additional | Three seeds on each dataset at 1, 10, 100 and 1,000 shots per basis. Reuse 100 shots at seed 0 and all six exact eight-level reference models. [Study design and counts](../experiments/gradients/shots/README.md) |

The gradient commands can run independently of the 40 reference training jobs. The sweep creates the two shared models if needed. Panels (a,c) of Figure 2 use both readouts of each classifier in the exact Born sweep. Panels (b,d) use the same readouts after training with sampled frequencies at eight levels. All training runs use 4,000 Adam updates, a batch of 250 distinct images per step, initial learning rate 0.003, cosine decay to a factor of 0.05, class-vector scale 2 and initial probability scale 1. The reference and additional 64-level runs use single precision. The new energy-gradient experiments use double precision. Shuffling and initialization use the run seed. Changing the precision can change the trajectory.

### Select the gradient source

Use `python experiments/gradients/train.py --help` for the matched eight-level experiment. The four allowed values of `--gradient-source` are listed below.

| Value | Input to the gradient calculation |
|---|---|
| `jax_automatic_differentiation` | Automatic derivative of the dense energy loss |
| `analytic_ground_state_expectations` | Explicit derivative evaluated in the simulated state vectors |
| `exact_born_probabilities` | Exact projective probabilities and linear reconstruction |
| `sampled_measurement_counts` | Multinomial frequencies and projection onto a pure state |

Only the sampled mode accepts and requires `--shots-per-basis`, a positive integer. Its independent sampling seed is `4186 + seed`. The original matched setting uses 100 draws for each of 15 bases, 10 candidates and 250 examples at every step. The final accuracy uses exact energies for all four modes. The CLI test runs two short jobs with 12 and 37 shots and checks invalid flag combinations.

```bash
python experiments/gradients/test_protocol.py
python experiments/gradients/train.py --dataset fashion --gradient-source sampled_measurement_counts --shots-per-basis 100 --seed 0 --steps 4000 --output-dir build/fashion
python experiments/gradients/sweep/train_born.py --dataset mnist --dimension 3 --steps 2 --output-dir build/small-sweep
```

For the optional accelerated preparation used for the 16 separate sweep jobs, install a C++ compiler with OpenMP and Intel MKL headers and runtime on Linux. Ensure `mkl_rt` is on the compiler and runtime library paths.

```bash
mkdir -p build
bash experiments/gradients/sweep/compile.sh build/solver.so
python reproduce.py sweep --solver build/solver.so
```

The shared library returns simulated lowest eigenvectors. The same probability reconstruction and derivative code runs with either solver. Every 250 updates the sweep saves parameters, optimizer state and diagnostics to a `.resume.npz` file. Rerunning the same command after interruption replays the batch indices and resumes from that file. The matched trainer starts each unfinished job from its seed.

## Reading the outputs

- `results/predictions/` and `experiments/fashion64/results/predictions/` hold the reference classes and both predicted labels in test order.
- `results/gradients/predictions.npz` stores every new energy prediction and both decisions for every exact Born classifier. Keys use the checkpoint filename without `.npz` followed by `_energy` or `_measurement`. The corresponding truth labels are `classes` in `results/predictions/<dataset>_d8_energy_seed0.npz`.
- `results/gradients/history.npz` uses the suffixes `_history` and `_checks`. Each history has the update number starting at 1 and the loss before the update. Matched runs also store the smallest ground-level gap, with `NaN` when unavailable in automatic differentiation mode. Check columns give the step, absolute loss error, largest absolute gradient component error and relative Euclidean gradient error against JAX at the same parameters.
- `experiments/gradients/sweep/summary.csv` contains the two correct counts and their disagreement count. The plotter uses these 18 rows directly and exports them alongside Figure 2. The second output table, `figure2_shots.csv`, comes from [the paired readouts](../experiments/gradients/shots/readouts.csv). The [scoring program](../experiments/gradients/shots/readouts.py) reconstructs both predictions from the 30 checkpoints. It stores the 24 additional test-label vectors in `experiments/gradients/shots/sampled_measurement.npz`. Only the eight-level points have three seeds. Bars show sample standard deviations across seeds. The insets plot the three energy accuracies for each of the two largest budgets and the exact reference using these same rows.
- `fixed-batch` repeats 20 draws at 100 and 1,000 shots per basis on the first 250 training images with the original eight-level reference operators held fixed. The four CSVs in `results/gradients/` record cosine similarity and relative gradient error. These are separate diagnostics from sampled training.
- `landscape` runs 28 conditions using seed-zero reference operators for each objective and dataset up to 32 levels. It starts from 400 labelled test images and 200 random states per condition, or 100 and 50 at 32 levels. [The endpoint check](../scripts/verify_minima.py) checks stationarity and curvature. Figure 5 uses the labelled starts for its counts.

### Comparing training objectives and initialisations

Run **python scripts/readout_comparison.py** offline to reproduce Table I. This combines the exact-probability energy runs of Figure 2 with the measurement classifier trained by automatic differentiation. The latter uses both test partitions in the reference checks. Differences are computed before rounding.

After restoring the reference checkpoints and preparing the data, run **python scripts/minima_d8.py**. Compare its standard output with [the archived summary](../results/minima_d8.csv) by dataset and seed. The rows use the first 400 labelled test images for each initialisation, adaptive Runge–Kutta integration, Newton refinement and the curvature check used for Figure 5. The additional 200 random starts for Fashion-MNIST seed 1 check for a minimum missed by the labelled starts. A blank random count means that control was omitted for that row. The minimum of the digit 1 found with seed 0 is absent for the other two seeds.

The descent of Sec. III C is integrated in double precision until the gradient norm falls below 10⁻⁶ and the largest eigenvalue of the matrix χ of Eq. (B9) is below one, and the minimum is then refined by Newton iteration. Two endpoints count as the same minimum if their distance is below 10⁻⁴√N, where N is the number of entries of the joint vector. The random starts have independent Gaussian pixel values with the means and standard deviations of the test subset and standard normal entries of the class vector.

## Two coupled qudits

The code of Sec. IV is in [experiments/two_qudits](../experiments/two_qudits/README.md). It uses NumPy and SciPy for the ground states and the analytical gradient, and Optax for Adam. All runs are in double precision on CPUs.

```bash
python reproduce.py two-qudit-check
python experiments/two_qudits/gradient_check.py halves
python experiments/two_qudits/gradient_check.py pairs
python experiments/two_qudits/check_measured_gradient.py
python experiments/two_qudits/ceiling.py
python experiments/two_qudits/train_pairs.py same 4 explicit 0 --steps 2 --output-dir build/example
python reproduce.py two-qudit-halves
python reproduce.py two-qudit-pairs
```

The first command is offline. It recounts all 71 runs from the stored labels and predictions, compares them with the two summary tables and with the plotted pair accuracies, and prints the accuracies for the divided images, the differences between the models with their standard errors, the accuracies for the pairs and the mean entanglement entropies next to the archived reference values. The next four commands need no images either. They compare the analytical gradient with finite differences, rebuild the gradient from the outcome probabilities of local measurements, and compute the largest balanced accuracy of a sum of two single-qudit scores. Their archived outputs are stored as logs in `experiments/two_qudits/stored/`. The last three commands need the image data. The two runner commands train every run of the [job lists](../experiments/two_qudits/jobs/README.md) whose model file is missing, and then rewrite the compact records and the tables. Use `--processes N` on Linux to compute the ground states in N worker processes. The results do not depend on N.

### Protocol

The protocol is that of Appendix C 1 of the paper: the first 20,000 training images, class-vector scale 2, 4,000 Adam updates, minibatches of 250, initial learning rate 0.003 with cosine decay to a factor of 0.05, initial probability scale 1 and the energy loss. The initial Gell-Mann coefficients are independent Gaussian random numbers with standard deviation ς/√(2d), and ς/d for the identity, where d is the number of levels of one qudit. For the divided images ς is the standard deviation of the entries of all training vectors (image and class vector). For the pairs it is the standard deviation over image A, image B and the class vector, where every training image enters once as A and once as B.

| Random numbers | Generator |
|---|---|
| Initial operators | `numpy.random.default_rng([seed, d])`. The single-qudit operators are drawn in the same order in every two-qudit model. The coupling J and the two-qudit part of the two-body class operators start at zero. |
| Minibatches | `numpy.random.default_rng([seed, 777])`: 250 distinct images for the divided images, 250 pairs drawn anew for the pairs |
| Test pairs | `numpy.random.default_rng([2026, 12, 23, 1])` for same or different, on MNIST and on Fashion-MNIST, and `numpy.random.default_rng([2026, 12, 23, 2])` for the sum modulo ten. The lists of 10,000 pairs of test images are stored. |

For the divided images the left half of an image is columns 0 to 13 and the right half columns 14 to 27. The model `single` is one qudit with the whole image, trained with these generators. Its accuracies therefore differ slightly from Table I of the paper, which uses the runs of Figure 2. For the pairs, half of each minibatch and of the test list are pairs of the same class. For these the class is uniform and the two images are distinct. For the other half the ordered pair of unequal classes is uniform. The model with the two-body class operators starts with the single-qudit class operators in the full square of Eq. (27), i.e., at the induced coupling. The option `induced@y4` multiplies the initial class operators by four. It is outside the protocol and is used for one control in Sec. IV B. The job lists also contain controls that the paper does not mention.

On the pair task the accuracies are balanced accuracies. The test lists of the two-label tasks hold 5,000 pairs of each label. In the list of the sum task the ten labels occur between 954 and 1,062 times, so the balanced accuracies of 10.2% and 86.7% differ from the plain accuracies of 10.62% and 86.68%.

### Stored records

- `experiments/two_qudits/stored/halves/` and `stored/pairs/` hold one file per run with the settings, the loss before each update (`loss_history`), the test labels (`labels`), both predictions (`pred_energy`, `pred_measurement`), the mean entanglement entropies for the true label, the other labels and the class-free state, and the smallest gap between the two lowest scores of a test item.
- `stored/test_pairs_same.npz`, `test_pairs_fsame.npz` and `test_pairs_sum.npz` hold the indices of the two test images of each pair, their classes and the label.
- `stored/summary_halves.csv` and `stored/summary_pairs.csv` list every run. `stored/fig6_pairs_values.csv` has the means and sample standard deviations of the supplementary pair plot.
- `stored/ceiling.log`, `gradient_check_halves.log`, `gradient_check_pairs.log` and `check_measured_gradient.log` are the outputs of the four check programs.

Measured training times on the CPUs of the paper ranged from about 100 s for a pair model at four levels to about 50 minutes for a model of the divided images at eight levels. The summary tables give the time of each run.
