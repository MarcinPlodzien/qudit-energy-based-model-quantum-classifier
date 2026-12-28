# How many measurements does training require at eight levels?

[Both readouts in Figure 2](readouts.csv) are evaluated on each trained classifier. The shaded reference column reuses the same six exact eight-level runs as the dimension sweep. Each mean in the shot panels is based on three seeds. Points are displaced horizontally to keep the two error bars distinct. The insets in [Figure 2(b,d)](../../../figures/fig2_born.pdf) show individual energy accuracies at 100 and 1,000 shots and for exact probabilities, with seeds 0, 1 and 2 from left to right. The supplementary [energy plot](../../../figures/fig_shots_d8.pdf) gives the individual runs for all budgets.

After restoring the checkpoints and images, run the following command at the repository root to recompute the readout comparison. It requires no additional training.

~~~bash
python experiments/gradients/shots/readouts.py
~~~

The horizontal axis gives the number of independent draws for each basis, candidate label and training image. The vertical axis gives classification accuracy on all 10,000 test examples after 4,000 Adam updates. In this plot each circle uses finite counts during training and exact class energies during inference. The dashed line marks the exact-probability reference.

[Accuracy plot](../../../figures/fig_shots_d8.pdf) · [Per-seed results](runs.csv) · [Means and sample standard deviations](summary.csv) · [Train](../train.py) · [Verify](evaluate.py) · [Plot](plot.py)

![Measured training at four budgets](../../../figures/fig_shots_d8.png)

## Reading the comparison

Each dataset has three matched initializations at every budget. The thin open markers denote the separate runs, shifted slightly horizontally for visibility. The connected markers are arithmetic means. The bars give one sample standard deviation over the three runs, using denominator two. The dashed line marks the mean of the three exact Born runs. Insets magnify the final two budgets. At 1,000 shots the mean accuracy is within 0.04 percentage points of the exact reference, while individual labels still differ.

A seed fixes the initialization and minibatch order. The independent random stream for the measurement counts starts from 4186 plus that seed. The spread across seeds includes all three sources of variability. The bars describe variation in training on a fixed split. They do not measure uncertainty from resampling the test set or isolate shot noise from initialization.

| Draws per basis | Draws for one candidate | Simulated preparations per training run |
|---:|---:|---:|
| 1 | 15 | 150 million |
| 10 | 150 | 1.5 billion |
| 100 | 1,500 | 15 billion |
| 1,000 | 15,000 | 150 billion |

Each image has ten candidate states. We measure the computational basis and 14 superposition bases. We then project the reconstructed matrix onto the eigenvector with the largest eigenvalue. The resulting estimator can be biased. Errors in preparation, rotations and final measurements are outside the experiment.

## Reproduce the study

Run the following commands from the repository root. The first uses the stored counts and the lightweight plotting environment. The second requires both datasets and the full environment described in the [reproduction guide](../../../docs/reproduction.md).

~~~bash
python experiments/gradients/shots/plot.py build/figures/fig_shots_d8.pdf
python reproduce.py shots
~~~

The runner checks for the 24 sampled and six exact checkpoints. It reuses any present in their prescribed locations and trains the remaining models. Two sampled models also occur in the four-way comparison. All six exact models also occur in the dimension sweep. Each is stored only once. To score existing checkpoints without training, run the following command.

~~~bash
python experiments/gradients/shots/evaluate.py
~~~

The evaluator reconstructs the operators in NumPy, scores all candidates, checks the initial parameter and batch digests, verifies the sample counts and compares predictions with the stored test energies. An optional temporary cache can be selected with the flag --cache. The flag --partial evaluates completed settings without writing new tables.

## Columns in the tables

A blank shot budget identifies the exact-probability calculation. Counts in the paired comparison use the exact classifier with the same seed as the reference. The column lost counts its correct labels that the sampled classifier misses. The column gained counts errors it corrects. Their difference, gained minus lost, divided by 100 gives the change in percentage points on 10,000 examples. Disagreements also include changes from one wrong label to another. The per-seed differences are computed before averaging.

For example, the seed-zero MNIST classifier trained at 100 shots per basis loses 80 correct decisions and gains 79. In 39 other cases it chooses a different wrong label. Its accuracy changes by just −0.01 percentage points although 198 predictions differ. The same calculation for Fashion-MNIST gives 208 lost, 195 gained and 110 changes between wrong labels.
