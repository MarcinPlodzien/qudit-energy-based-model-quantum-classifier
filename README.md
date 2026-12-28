# Energy-based quantum machine learning model for classification with qudits

This repository accompanies the paper by Marcin Płodzień. A classifier assigns one Hamiltonian to each candidate label. Its lowest eigenvalue sets the class score. We train the operators by reconstructing the loss gradient from simulated projective measurements on a single qudit. The last part of the paper places the input on two qudits and compares them with and without an interaction. The [two-qudit code and its stored results](experiments/two_qudits/README.md) are in a separate folder.

**Start with the [two-level example](examples/measured_gradient.py)** to see how three sets of outcome probabilities give one loss derivative. The example runs offline and checks the result by finite differences. For a full derivation and the connection between the paper and the code, see the [implementation guide](docs/implementation.md).

The [companion notebook](notebook/00_analytics_and_numerics.ipynb) rederives the analytical results of the paper, with background and longer derivations that the paper leaves out. It verifies each identity with SymPy and compares it with an independent numerical evaluation. A [rendered copy](notebook/00_analytics_and_numerics.html) and a [guide to its sections](notebook/README.md) are in the same folder.

## Reproduce the figures offline

Use Python 3.13 in a fresh environment. The following commands run from the repository root on Linux or macOS.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-figures.txt
python reproduce.py demo
python reproduce.py check
python reproduce.py two-qudit-check
python reproduce.py figures
```

On Windows, create the environment with `py -3.13 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Once the dependencies are installed, these four commands use only local files. The example should report a gradient of about `0.18416783`. The check recounts test predictions and verifies the training records. The two-qudit check recounts the 71 two-qudit runs and prints the numbers behind Sec. IV next to the archived reference values. The five paper figures, the supplementary plot and both tables for Figure 2 appear in `build/figures/`. The [archived figures](figures/) remain available for comparison.

## Train a model

Install the full CPU environment, run the tests and download the original image splits. The data command verifies the decoded images and labels against the arrays used in the paper.

```bash
python -m pip install -r requirements.txt
python reproduce.py test
python reproduce.py data
python experiments/gradients/train.py --dataset mnist --gradient-source sampled_measurement_counts --shots-per-basis 37 --steps 2 --output-dir build/example
```

This two-update example exercises simulated sampling, tomography and Adam. A two-qudit model is trained in the same way, for example `python experiments/two_qudits/train_pairs.py same 4 explicit 0 --steps 2 --output-dir build/example`. For the complete experiments follow the [reproduction guide](docs/reproduction.md). It documents each command, file format, seed and dependency. `python reproduce.py --help` lists the available tasks.

## Find a result

| Paper result | Archived evidence | Code |
|---|---|---|
| Fig. 1 · example and readouts | [Example energies](results/concept_energies.npz) | [Draw the diagram](scripts/plot_fig_concept.py) |
| Fig. 2 · accuracy versus dimension and training shots | [18 dimension rows](experiments/gradients/sweep/figure2.csv) · [30 shot-study rows](experiments/gradients/shots/readouts.csv) | [Train](experiments/gradients/sweep/train_born.py) · [Evaluate](experiments/gradients/sweep/evaluate.py) · [Evaluate both readouts at eight levels](experiments/gradients/shots/readouts.py) · [Plot](experiments/gradients/sweep/figure2.py) |
| Figs. 3 and 4 · energy lowering and confusion | [Reference summaries](results/results_summary.npz) · [paired counts](results/paired_sweep.csv) | [Plot](scripts/plot_figures.py) |
| Fig. 5 · prototypes and numbers of minima | [Endpoint checks](results/minima.csv) · [arrays](results/minima_summary.npz) | [Descend](scripts/descend_energy_landscape.py) · [Verify](scripts/verify_minima.py) · [Plot](scripts/figure5.py) |
| Eight-level gradient comparison | [Results](experiments/gradients/summary.csv) · [traces](results/gradients/history.npz) | [Train](experiments/gradients/train.py) · [Reconstruct](experiments/gradients/tomography.py) · [Verify](experiments/gradients/verify.py) |
| Fig. 2(b,d) · individual runs and supplementary energy plot | [Individual runs](experiments/gradients/shots/runs.csv) · [means and sample SDs](experiments/gradients/shots/summary.csv) | [Study design](experiments/gradients/shots/README.md) · [Plot](experiments/gradients/shots/plot.py) |
| Fashion-MNIST at 64 levels | [Per-seed counts](experiments/fashion64/paired.csv) · [summary](experiments/fashion64/summary.csv) | [Compare](experiments/fashion64/summarise.py) |
| Table I · both readouts, each trained with its own loss | [Counts](experiments/gradients/sweep/figure2.csv) · [measurement classifiers](results/checks.csv) | [Print the table](scripts/readout_comparison.py) |
| Sec. IV C · one image divided between two qudits | [22 runs](experiments/two_qudits/stored/summary_halves.csv) · [labels, predictions and loss of each run](experiments/two_qudits/stored/halves) | [Model](experiments/two_qudits/core.py) · [Train](experiments/two_qudits/train_halves.py) · [Print the accuracies](experiments/two_qudits/report.py) |
| Sec. IV B · pairs of images, with a supplementary plot | [Plotted values](experiments/two_qudits/stored/fig6_pairs_values.csv) · [49 runs](experiments/two_qudits/stored/summary_pairs.csv) · [records of each run](experiments/two_qudits/stored/pairs) · [test pairs](experiments/two_qudits/stored/test_pairs_same.npz) | [Draw pairs](experiments/two_qudits/pairs.py) · [Train](experiments/two_qudits/train_pairs.py) · [Plot](experiments/two_qudits/figure6.py) |
| Secs. IV A and IV B · bound of 75% for uncoupled qudits, gradient checks and local measurements | [Bound](experiments/two_qudits/stored/ceiling.log) · [finite differences](experiments/two_qudits/stored/gradient_check_pairs.log) · [gradient from probabilities](experiments/two_qudits/stored/check_measured_gradient.log) | [Bound](experiments/two_qudits/ceiling.py) · [Gradient check](experiments/two_qudits/gradient_check.py) · [Measurement](experiments/two_qudits/measurement.py) |

The [run manifest](results/run_manifest.csv) lists the 90 distinct training runs of the single qudit. The [job lists](experiments/two_qudits/jobs/README.md) give the 71 two-qudit runs. Figure 2 compares two decisions for the same operators trained on the energy loss. Panels (a,c) use 18 exact-probability classifiers. Panels (b,d) reuse the six eight-level classifiers and add 24 models trained with sampled outcomes. In panels (b,d) the insets show the three energy accuracies at each of the two largest budgets and for the exact reference. The open circles run from seed 0 to seed 2 within each group. The separate energy plot below also shows individual runs at one and ten shots. Both test decisions are evaluated exactly. The separate 64-level control uses automatic differentiation. Figures 1, 3, 4 and 5 use the original reference operators. Sec. IV uses the two-qudit runs, which are trained in double precision with the analytical gradient.

The repository stores the test labels, the predictions and the training records of every run. The trained operators (checkpoints) and the image data are not part of the repository. The images are downloaded by `python reproduce.py data`. The checkpoints of the single-qudit and of the two-qudit runs are available from the author on request.

## What the simulations establish

We trained the eight-level energy classifier with four finite budgets and an exact Born reference. Within each seed, all five runs use the same starting parameters and minibatches. Every model is evaluated with exact class energies on 10,000 test images. The entries are mean accuracy (%) ± one sample standard deviation over three training seeds.

![Test accuracy versus training shots per basis on MNIST and Fashion-MNIST](figures/fig_shots_d8.png)

| Training shots per basis | MNIST | Fashion-MNIST |
|---:|---:|---:|
| 1 | 78.01 ± 5.25 | 73.20 ± 5.23 |
| 10 | 94.38 ± 0.44 | 84.94 ± 0.35 |
| 100 | 96.24 ± 0.13 | 86.58 ± 0.21 |
| 1,000 | 96.32 ± 0.04 | 86.65 ± 0.32 |
| Exact Born probabilities | 96.30 ± 0.04 | 86.61 ± 0.17 |

At 100 shots per basis the mean accuracy differs from the exact reference by less than 0.07 percentage points on each dataset. The classifiers still disagree on an average of 178 digits and 472 images of clothing per test set. At one shot the mean accuracy drops by 18.29 and 13.41 percentage points respectively.

See the [study design and paired counts](experiments/gradients/shots/README.md) and [vector figure](figures/fig_shots_d8.pdf). The 100-shot setting represents 15 billion simulated state preparations per training run. The simulation assumes ideal ground-state preparation and basis rotations. Three seeds on a single split give a descriptive comparison. Accuracy with noisy inference, imperfect state preparation and device latency remains untested.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) for attribution. The classifier code is distributed under the [MIT license](LICENSE). The pinned [Quimera.jax source](vendor/README.md) retains its own [license](vendor/Quimera.LICENSE). The training datasets are obtained separately from the [MNIST mirror](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). See the [data loader](src/qudit_classifier/datasets.py) for the original references.
