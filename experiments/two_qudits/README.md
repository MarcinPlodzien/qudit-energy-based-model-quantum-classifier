# Two coupled qudits

Code and stored results of Sec. V and Appendix C of the paper. Each of two qudits of d levels receives its own part of the input, and the label is shared. The models differ in the terms of the Hamiltonian that act on both qudits: none (`uncoupled`), the products of the squared class term (`induced`), a trainable interaction (`explicit`), both (`induced+explicit`), or class operators that act on both qudits (`twobody_class`).

Run `python reproduce.py two-qudit-check` from the repository root. It needs NumPy only. It recounts every run from the stored predictions and prints Table I, the values of Figure 6 and the other numbers of Sec. V next to the values of the paper. `python reproduce.py figures` draws Figure 6.

| File | Content |
|---|---|
| [core.py](core.py) | Hamiltonians of the six models, ground states, energy loss with its analytical gradient, both readouts, entanglement entropy |
| [train_halves.py](train_halves.py) | One image divided between two qudits (Table I) |
| [train_pairs.py](train_pairs.py) | A pair of images with the tasks `same`, `fsame` and `sum` (Figure 6, Sec. V C) |
| [pairs.py](pairs.py) | Drawing of the pairs and the fixed test lists |
| [trainer.py](trainer.py) · [data.py](data.py) | Adam loop and settings; images from the loader of the package |
| [measurement.py](measurement.py) · [check_measured_gradient.py](check_measured_gradient.py) | Gradient from the outcome probabilities of local measurements (Appendix C 1 and C 3) and its check |
| [gradient_check.py](gradient_check.py) | Analytical gradient against finite differences |
| [ceiling.py](ceiling.py) | Largest balanced accuracy of a sum of two single-qudit scores (Appendix C 2) |
| [stored.py](stored.py) · [report.py](report.py) · [figure6.py](figure6.py) | Compact records, the numbers of the paper and Figure 6 |
| [jobs](jobs/README.md) | The runs that were made |
| [stored](stored) | Compact records of the 71 runs, test pairs, summary tables and logs of the checks |

The trained operators are written to `results/`, which is not part of the repository. The [reproduction guide](../../docs/reproduction.md#two-coupled-qudits) gives the protocol, the random-number generators and the file formats.
