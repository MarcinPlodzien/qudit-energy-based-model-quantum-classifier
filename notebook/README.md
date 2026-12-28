# Companion notebook: energy-based quantum machine learning model for classification with qudits

Derivations and numerics accompanying

> M. Płodzień, *Energy-based quantum machine learning model for classification with qudits*.

The notebook `00_analytics_and_numerics.ipynb` re-derives the analytical results of the paper in the order of the paper, adds background and derivations that the paper leaves out, verifies each identity with SymPy, exactly or at random points with 30-digit precision, and compares it with an independent numerical evaluation. A failed identity stops the notebook. A rendered copy is in `00_analytics_and_numerics.html`.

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
| 1 Hopfield network | Background for Sec. III C, not derived in the paper |
| 2 Boltzmann machine | Background for Sec. I, not derived in the paper |
| 3 Quantum Boltzmann machines | Background for Sec. I, not derived in the paper |
| 4 Operators and displacement Hamiltonian | Secs. II A, II B, Eqs. (1b), (3)–(5) |
| 5 Hamiltonians and energies | Secs. II A, II C, Eqs. (1), (2), (6)–(8), (18); free energy only in the notebook |
| 6 Bound for commuting pixel and class operators | Sec. II D; App. B 5, Eqs. (B12), (B13) |
| 7 Training and analytical gradient | Sec. II E, II E 1, Eqs. (9)–(15); App. B 1, Eqs. (B1)–(B3) |
| 8 Reconstruction from Born probabilities | Sec. II E 2, Eq. (16); App. A, Eqs. (A1)–(A3) |
| 9 Measurement readout | Sec. II F, Eqs. (17)–(24); App. B 4, Eqs. (B10), (B11) |
| 10 Response of the ground state | Sec. II F; App. B 2, Eqs. (B4)–(B6) |
| 11 Update at fixed state | Supplementary, not in the paper |
| 12 Energy landscape and shift of the prototypes | Sec. III C, Eqs. (25), (26); App. B 3, Eqs. (B7)–(B9); shift only in the notebook |
| 13 Counting | Secs. II B, II E 2; App. C 1, Eq. (C1) |
| 14 Two coupled qudits: Hamiltonians and derivatives | Sec. IV A, Eqs. (27)–(29); derivatives and coefficient counts only in the notebook |
| 15 Bound for separate qudits | Sec. IV B, Eq. (30) |
| 16 Gradient for a register from local measurements | Sec. IV A (last paragraph); derivation only in the notebook |
| 17 Classifier trained from start to finish | Secs. II, III on the 8×8 digits of scikit-learn |
| 18 Stored models of the paper | Sec. III A; App. C 2, Table I at d = 8 (needs the image data and the stored models, see below) |

## Run

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace 00_analytics_and_numerics.ipynb
jupyter nbconvert --to html 00_analytics_and_numerics.ipynb
```

All computations run on the CPU. Sections 1–17 need no external data. Section 18 reads `data/mnist.npz` and `data/fashion_mnist.npz`, written by `python reproduce.py data`, and the stored models of the checkpoint archive extracted over the repository root. It is skipped when they are absent.
