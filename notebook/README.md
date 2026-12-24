# Companion notebook: energy-based quantum classifier with qudits

Derivations and numerics accompanying

> M. Płodzień, *Energy-based quantum classifier with qudits*.

The notebook `00_analytics_and_numerics.ipynb` re-derives the analytical results of the paper in the order of the paper, verifies each identity with SymPy, exactly or at random points with 30-digit precision, and compares it with an independent numerical evaluation. A failed identity stops the notebook. A rendered copy is in `00_analytics_and_numerics.html`.

| file | content |
|---|---|
| `00_analytics_and_numerics.ipynb` | derivations (SymPy) and numerics |
| `qudit_ebm.py` | numerical routines: Gell-Mann basis, data Hamiltonian, both readouts, gradient from projectors, measurement bases and reconstruction, descent in the joint vector, Adam; for registers of several qudits the Hamiltonians, the derivatives of the energy, and the local means and correlators from joint measurement settings |
| `build_notebook.py` | script that generates the notebook |
| `requirements.txt` | Python dependencies |
| `figures/` | figures written by the notebook |

## Correspondence with the paper

| notebook section | paper |
|---|---|
| 1 Hopfield network | Sec. II A, Eqs. (1), (2) |
| 2 Boltzmann machine | Sec. II B, Eqs. (3)–(5) |
| 3 Quantum Boltzmann machines | Sec. II C, Eqs. (6), (7) |
| 4 Operators and displacement Hamiltonian | Sec. III A, III B, Eqs. (8)–(11); App. A 1 |
| 5 Hamiltonians and energies | Sec. III C, Eqs. (12)–(17), (31) |
| 6 Bound for commuting pixel and class operators | Sec. III C (last paragraph); App. A 9, Eqs. (A51), (A52) |
| 7 Training and analytical gradient | Sec. III D, Eqs. (18)–(25); App. A 3, A 4 |
| 8 Reconstruction from Born probabilities | Sec. III D 2, Eqs. (26)–(29); App. A 2 |
| 9 Measurement readout | Sec. III E, Eqs. (30)–(38); App. A 8 |
| 10 Response of the ground state | Sec. III E, Eqs. (39), (40); App. A 6 |
| 11 Update at fixed state | App. A 5 |
| 12 Energy landscape and shift of the prototypes | Sec. IV C, Eqs. (41), (42); App. A 7 |
| 13 Counting | Sec. III B, III D 2; App. B, Eq. (B1) |
| 14 Two coupled qudits: Hamiltonians and derivatives | Sec. V A, Eqs. (43)–(45), coefficient counts of Sec. V B; App. C 1, Eqs. (C1)–(C3) |
| 15 Bound for separate qudits | Sec. V C, Eq. (46); App. C 2, Eqs. (C4), (C5) |
| 16 Gradient for a register from local measurements | Sec. V A; App. C 3, Eqs. (C6)–(C11) |
| 17 Classifier trained from start to finish | Secs. III, IV on the 8×8 digits of scikit-learn |
| 18 Stored models of the paper | Sec. IV A; App. B 2, Table II at d = 8 (needs the image data and the stored models, see below) |

## Run

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace 00_analytics_and_numerics.ipynb
jupyter nbconvert --to html 00_analytics_and_numerics.ipynb
```

All computations run on the CPU. Sections 1–17 need no external data. Section 18 reads `data/mnist.npz` and `data/fashion_mnist.npz`, written by `python reproduce.py data`, and the stored models of the checkpoint archive extracted over the repository root. It is skipped when they are absent.
