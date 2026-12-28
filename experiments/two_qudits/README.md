# Two coupled qudits

Code and stored results of Sec. IV of the paper. The paper describes the outcome, and the protocol, the numbers and the checks are documented here. Each of two qudits of d levels receives its own part of the input, and the label is shared. The models differ in the terms of the Hamiltonian that act on both qudits: none (`uncoupled`), the products of the squared class term (`induced`), a trainable interaction (`explicit`), both (`induced+explicit`), or class operators that act on both qudits (`twobody_class`).

Run `python reproduce.py two-qudit-check` from the repository root. It needs NumPy only. It recounts every run from the stored predictions and prints the accuracies for the divided images, the accuracies for the pairs and the other numbers behind Sec. IV next to the archived reference values. `python reproduce.py figures` also draws the accuracies for the pairs, a supplementary plot that is not in the paper.

| File | Content |
|---|---|
| [core.py](core.py) | Hamiltonians of the six models, ground states, energy loss with its analytical gradient, both readouts, entanglement entropy |
| [train_halves.py](train_halves.py) | One image divided between two qudits (Sec. IV C) |
| [train_pairs.py](train_pairs.py) | A pair of images with the tasks `same`, `fsame` and `sum` (Sec. IV B) |
| [pairs.py](pairs.py) | Drawing of the pairs and the fixed test lists |
| [trainer.py](trainer.py) · [data.py](data.py) | Adam loop and settings; images from the loader of the package |
| [measurement.py](measurement.py) · [check_measured_gradient.py](check_measured_gradient.py) | Gradient from the outcome probabilities of local measurements (end of Sec. IV A; [notebook](../../notebook/README.md), Secs. 14 and 16) and its check |
| [gradient_check.py](gradient_check.py) | Analytical gradient against finite differences |
| [ceiling.py](ceiling.py) | Largest balanced accuracy of a sum of two single-qudit scores (Sec. IV B) |
| [stored.py](stored.py) · [report.py](report.py) · [figure6.py](figure6.py) | Compact records, the numbers behind Sec. IV, and the supplementary plot of the pair accuracies |
| [jobs](jobs/README.md) | The runs that were made |
| [stored](stored) | Compact records of the 71 runs, test pairs, summary tables and logs of the checks |

The trained operators are written to `results/`, which is not part of the repository. The [reproduction guide](../../docs/reproduction.md#two-coupled-qudits) gives the protocol, the random-number generators and the file formats.
