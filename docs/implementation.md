# From probabilities to an Adam update

## What the simulator prepares

An image contributes 784 pixel coordinates. For a candidate class $k$ append ten coordinates $y^{(k)}=2(e_k-f)$, where $f$ is the frequency vector of the 20,000 training labels. Each coordinate $a$ of the resulting vector $z$ has its own Hermitian operator $Z_a$. Expand the operator in the identity and the $d^2-1$ traceless Gell-Mann generators. The latter obey $\mathrm{Tr}(\lambda_i\lambda_j)=2\delta_{ij}$. The [operator routines](../src/qudit_classifier/operators.py) implement this ordering and its inverse.

$$
H(z)=\tfrac12\sum_a (Z_a-z_a I)^2,\qquad
E_k=\lambda_{\min}(H(x,y^{(k)})),\qquad
p_k=\frac{\exp(-\gamma E_k)}{\sum_j\exp(-\gamma E_j)}.
$$

The energy readout selects the smallest $E_k$. The measurement readout prepares one common state, the ground state at $y=0$. It evaluates all candidate Hamiltonians in this same state. The lowest expectation is equivalent to the largest $y^{(k)}\cdot\langle Y\rangle-\|y^{(k)}\|^2/2$. This equality and the variational bound between the two energies are checked in [the sweep evaluator](../experiments/gradients/sweep/evaluate.py).

**Measurement readout** describes the final decision rule. **Measurement statistics for training** supply an estimator of the energy-loss gradient. They have separate roles. The common-state loss also depends on the change of that state with the operators. Its training uses JAX automatic differentiation.

## What one measurement supplies

In [the eight-level trainer](../experiments/gradients/train.py), `prepare` diagonalizes the simulated Hamiltonian for every image and candidate. For each normalized ground state $v$, `born` returns the squared magnitudes of its projections on each measurement basis. The last two dimensions of that array index the basis and the outcome. These Born probabilities describe measurement outcomes conditional on a candidate. The ten softmax probabilities $p_k$ above describe the candidate labels conditional on the image.

For each pair $i<j$, let $r_\pm$ denote probabilities for $(|i\rangle\pm|j\rangle)/\sqrt2$ and $s_\pm$ for $(|i\rangle\pm i|j\rangle)/\sqrt2$. The bra for $s_+$ contains $-i$. Thus the linear estimate of the projector has entries

$$
\rho_{ii}=|v_i|^2,\qquad
\rho_{ij}=\tfrac12[(r_+-r_-)-i(s_+-s_-)],\qquad
\rho_{ji}=\rho_{ij}^*.
$$

The populations come from the computational basis. In [tomography.py](../experiments/gradients/tomography.py) each nonzero three-bit mask pairs level `i` with `i ^ mask`. Each mask gives four disjoint pairs, each unordered pair occurs once, and there are two bases per mask. Including populations gives 15 bases. The general [dimension sweep](../experiments/gradients/sweep/train_born.py) evaluates the same pair probabilities directly for all $i<j$. This also works for odd $d$.

For `sampled_measurement_counts`, draw one multinomial sample of size $N$ per basis, image and candidate. Relative frequencies replace the probabilities. The linear estimate can have negative eigenvalues. We take the projector onto its largest-eigenvalue eigenvector before estimating both the energy and derivative. The projection and softmax can introduce bias. The finite-shot test measures their combined effect over training.

## Loss derivative and optimizer

Assume a nondegenerate ground level. Hellmann–Feynman gives the derivative of its energy from its projector. For a minibatch of size $B$, labelled examples $(x_n,t_n)$, and mean cross-entropy $\mathcal L=-B^{-1}\sum_n \log p_{n,t_n}$, define

$$
w_{nk}=\frac{\gamma}{B}(\mathbf 1_{k=t_n}-p_{nk}),\qquad
S=\sum_{nk}w_{nk}\rho_{nk},\qquad
M_a=\tfrac12(Z_a S+S Z_a)-\sum_{nk}w_{nk}z_{nka}\rho_{nk}.
$$

With $Z_a=\sum_\mu c_{a\mu}G_\mu$ and $G_0=I$, the gradients used by Adam are

$$
\frac{\partial\mathcal L}{\partial c_{a\mu}}=\mathrm{Tr}(M_a G_\mu),\qquad
\frac{\partial\mathcal L}{\partial\log\gamma}=\sum_{nk}w_{nk}E_{nk}.
$$

The energy is computed as $\mathrm{Tr}(\rho H)$. Once the simulator has produced the statistics, the derivative calculation needs only the known Hamiltonians, coordinates, parameters, labels and reconstructed projectors. For the identity coefficient take the trace of $M_a$. Each pair of off-diagonal generators gives $2\,\mathrm{Re}(M_a)_{ij}$ and $-2\,\mathrm{Im}(M_a)_{ij}$. The cumulative diagonal sums supply the remaining $d-1$ coefficients. Contracting candidates and images first avoids storing 794 derivatives for every state.

| Quantity | Shape | Implementation |
|---|---|---|
| Pixel and class coefficients | $(784,d^2)$ and $(10,d^2)$ | `w` and `v` in the parameter dictionary |
| Scale | scalar | `log_gamma`, initialized to zero |
| Operators | $(794,d,d)$ | `operators_from_parameters` |
| Candidate states | $(250,10,d)$ | lowest eigenvectors |
| Grouped probabilities at eight levels | $(250,10,15,8)$ | `born` |
| Projectors | $(250,10,d,d)$ | `reconstruct` |
| Loss gradient | same structure as parameters | `evaluate` at eight levels or `gradient` in the sweep |

At $d=8$ there are 50,816 real operator coefficients and one logarithmic scale. The separate comparison against JAX runs before the update at identical parameters and batch indices. Only the selected gradient reaches Optax. Adam accumulates moments and applies a cosine learning-rate schedule. The analytic calculation concerns the derivative of the loss.

For an image of side $L$ with $K$ classes, each of the $L^2+K$ operators has one identity coefficient and $d^2-1$ traceless coefficients. Sampling takes place once per candidate, basis and image. If $T$ updates use $B$ images each, $M$ bases and $S$ shots per basis, the protocol calls for $T B K M S$ ground-state preparations. At eight levels, 15 bases and ten classes, ten shots per basis give 1,500 preparations per image. A run of 4,000 batches of 250 images thus requires 1.5 billion preparations. No factor for the pixel count is needed at fixed settings because all the operator gradients reuse each reconstructed projector. The calculation does not estimate device runtime or the shots needed for a prescribed gradient precision.


## Numerical checks

The [small example](../examples/measured_gradient.py) checks one coefficient against a finite difference. The [tomography tests](../tests/test_tomography.py) use complex amplitudes of both signs, check coverage and normalization, and test the projected state. The [formula checks](../scripts/check_paper_formulas.py) exercise the matrix and scale derivatives. The [independent eight-level evaluator](../experiments/gradients/verify.py) reconstructs all ten energies from the final coefficients with NumPy and checks the full test set.

The exact eight-level trajectories use the same initial parameters and random batches. At 21 common checkpoints their largest absolute gradient component discrepancy relative to the reference JAX loss is below $2.2\times10^{-14}$. At a degenerate minimum the nondegenerate derivative can fail. The protocol assumes an ideal preparation of each candidate ground state and access to the listed bases. The code simulates this assumption and provides no physical device driver.
