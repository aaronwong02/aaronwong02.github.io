---
layout: post
title: "Cracking the PINN Training Bottleneck: A Deep Dive into PINNACLE"
date: 2026-12-20
categories: [scientific-ml, pde-solvers]
tags: [pinn, ntk, adaptive-sampling, nystrom-approximation, pde, physics-informed-ml]
---

Training Physics-Informed Neural Networks (PINNs) is notoriously finicky. Unlike standard deep learning where you minimize a single loss over one homogeneous dataset, a PINN optimizes a **composite loss function** made up of competing point types:

* **Experimental (EXP) points ($X_s$):** Ground-truth measurements or high-fidelity simulation data.
* **PDE Collocation (CL) points ($X_p$):** Interior points where the governing PDE residual must be zero.
* **Initial/Boundary Condition (IC/BC) CL points ($X_b$):** Boundary points enforcing ICs and BCs.

Past adaptive sampling methods treated these point types in isolation—typically picking PDE collocation points where the residual was highest while leaving IC/BC or EXP points alone. In **PINNACLE** (*PINN Adaptive Collocation and Experimental Points Selection*, [Lau et al., ICLR 2024](https://arxiv.org/pdf/2404.07662)), researchers from the National University of Singapore and CNRS@CREATE flip this on its head by **jointly optimizing *all* point types at once**, automatically shifting the training budget between them as training progresses.

---

## 1. The NTK Mechanism: What Does It Reflect in Training?

When you take a gradient descent (GD) step on a neural network with a small learning rate $\eta$, the parameters move by $\theta_{t+1} - \theta_t = -\eta \nabla_\theta \mathcal{L}$. By the chain rule, the change in the network's output residual $R_{\theta_t}(z)$ at *any* point $z$ (even a point not in your training batch) is governed by the **empirical Neural Tangent Kernel (eNTK)**, $\Theta_t$:

$$\Delta R_{\theta_t}(z; Z) \approx -\eta \Theta_t(z, Z) R_{\theta_t}(Z)$$

where the kernel entry between two points $z$ and $z'$ is the inner product of their parameter gradients:

$$\Theta_t(z, z') = \nabla_\theta F[\hat{u}_{\theta_t}](z) \nabla_\theta F[\hat{u}_{\theta_t}](z')^\top$$

Here is the crucial insight from PINNACLE: instead of treating EXP, PDE, and IC/BC points separately, it puts them all into one **augmented input space** $\mathcal{Z} = \mathcal{X} \times \{s, p, b\}$ and uses a general operator $F$ ($F[h](x,s)=h(x)$, $F[h](x,p)=\mathcal{N}[h](x)$, $F[h](x,b)=\mathcal{B}[h](x)$). Building the eNTK over this augmented space yields a **block matrix**:

$$\Theta_t = \begin{bmatrix} \Theta_{t,ss} & \Theta_{t,sp} & \Theta_{t,sb} \\ \Theta_{t,ps} & \Theta_{t,pp} & \Theta_{t,pb} \\ \Theta_{t,bs} & \Theta_{t,bp} & \Theta_{t,bb} \end{bmatrix}$$

**What does this actually reflect during training?**
* **Cross-information coupling (off-diagonal blocks):** Entries like $\Theta_{t,sp}$ directly measure how pushing down the PDE residual at point $x_p$ via gradient descent pulls down the solution error at an experimental point $x_s$. Prior NTK studies for PINNs only looked at the diagonal blocks ($\Theta_{t,ss}, \Theta_{t,pp}$), missing this interaction.
* **Two concurrent training processes:** By decomposing $\Theta_t$ into its eigenvalues $\lambda_{t,i}$ and eigenfunctions $\psi_{t,i}$ via Mercer's theorem ($\Theta_t(z,z') = \sum_{i=1}^\infty \lambda_{t,i} \psi_{t,i}(z)\psi_{t,i}(z')$), the authors reveal that PINN training is really two things happening at once:
  1. **Information propagation:** Residual components aligned with the dominant eigenfunctions (largest $\lambda_{t,i}$) decay exponentially fast, at a rate proportional to $\eta \lambda_{t,i}$.
  2. **Kernel evolution:** Because finite-width networks aren't truly frozen in the infinite-width NTK regime, the eigenfunctions themselves gradually evolve over training to better match the true PDE solution.

## 2. Low-Rank Approximation: Making the NTK Computable

Computing the exact eNTK and its eigendecomposition over a large pool of candidate points $Z_{\text{pool}}$ is computationally brutal. If $|Z_{\text{pool}}| = N_{\text{pool}}$, forming the full matrix costs $O(N_{\text{pool}}^2)$ in memory and $O(N_{\text{pool}}^3)$ to diagonalize.

Fortunately, **eNTK eigenvalues decay rapidly**—meaning the matrix is effectively low-rank, and only the top dominant eigenfunctions dictate how the network learns. PINNACLE exploits this using the **Nyström approximation**:

1. **Sample a small reference set:** Pick a random subset $Z_{\text{ref}} \subset Z_{\text{pool}}$ of size $p \ll N_{\text{pool}}$.
2. **Eigendecompose the small matrix:** Compute the eigenvectors $\tilde{v}_{t,i}$ and eigenvalues $\tilde{\lambda}_{t,i}$ of the much smaller $p \times p$ matrix $\Theta_t(Z_{\text{ref}})$.
3. **Project back to the full pool (the Nyström extension):** Once you have the eigendecomposition on the tiny reference set, you don't need to eigendecompose the full $N_{\text{pool}} \times N_{\text{pool}}$ matrix at all. Instead, you **extend** each eigenvector $\tilde{v}_{t,i}$ to *any* candidate point $z \in Z_{\text{pool}}$ by measuring how strongly $z$ correlates with the reference set via the rectangular cross-kernel $\Theta_t(z, Z_{\text{ref}})$:

$$\hat{\psi}_{t,i}(z) = \sqrt{|Z_{\text{ref}}|} \, \tilde{\lambda}_{t,i}^{-1} \, \Theta_t(z, Z_{\text{ref}}) \tilde{v}_{t,i}, \qquad \hat{\lambda}_{t,i} = |Z_{\text{ref}}|^{-1} \tilde{\lambda}_{t,i}$$

**Why this projection works mathematically:**
* $\Theta_t(z, Z_{\text{ref}}) \tilde{v}_{t,i}$ computes a weighted average of the kernel similarities between the new point $z$ and the reference points $Z_{\text{ref}}$, weighted by the $i$-th eigenvector.
* Dividing by $\tilde{\lambda}_{t,i}$ normalizes the projection back to the proper scale of the eigenfunction (since applying the kernel operator $T_{\Theta_t}$ to $\psi_i$ multiplies it by $\lambda_i$, dividing by $\tilde{\lambda}_{t,i}$ undoes that scaling).
* The $\sqrt{|Z_{\text{ref}}|}$ and $|Z_{\text{ref}}|^{-1}$ factors adjust for the discrete sample size of $Z_{\text{ref}}$ so the approximate eigenfunctions and eigenvalues match the scale of the continuous kernel operator.

This avoids ever constructing the full $N_{\text{pool}} \times N_{\text{pool}}$ matrix—you only compute a $p \times p$ matrix and a rectangular $N_{\text{pool}} \times p$ cross-kernel—while keeping a tight theoretical error bound (**Proposition 1**): $|\alpha(Z) - \hat{\alpha}(Z)| \le \mathcal{O}(N_{\text{pool}}/p) \cdot \|R_{\theta_t}(Z)\|_2^2$.

## 3. Transforming the NTK into a Score: The Convergence Degree

Knowing the training dynamics is great, but how do you turn a kernel into a single scalar score that tells you *"how useful is this candidate set $Z$?"*

Rather than measuring the change in residual $\Delta R_{\theta_t}(z; Z)$ at a single validation point (which biases the score toward that validation set), PINNACLE measures the **size of the entire residual-change function** across the domain using its squared norm in the **Reproducing Kernel Hilbert Space (RKHS)** $\mathcal{H}_{\Theta_t}$ induced by the eNTK. They call this the **convergence degree**, $\alpha(Z)$:

$$\alpha(Z) \triangleq \|\Delta R_{\theta_t}(\cdot; Z)\|_{\mathcal{H}_{\Theta_t}}^2 = \sum_{i=1}^\infty \lambda_{t,i} \, a_{t,i}(Z)^2$$

### Breaking down the formula piece by piece

1. **The residual change function in eigenbasis:** Ignoring the learning rate constant $\eta$, one GD step on batch $Z$ shifts the residual at any point $z$ by:
   $$\Delta R_{\theta_t}(z; Z) \propto \sum_{i=1}^\infty \lambda_{t,i} \, a_{t,i}(Z) \, \psi_{t,i}(z)$$
   where $a_{t,i}(Z) = \langle \psi_{t,i}(Z), R_{\theta_t}(Z) \rangle$ is the dot product between the $i$-th eigenfunction and the current residuals on $Z$—measuring how much the error on $Z$ points along eigenfunction $\psi_{t,i}$.

2. **Why the RKHS norm introduces a single $\lambda_{t,i}$ factor:** In the RKHS $\mathcal{H}_{\Theta_t}$, the eigenfunctions are orthogonal with inner product $\langle \psi_{t,i}, \psi_{t,j} \rangle_{\mathcal{H}_{\Theta_t}} = \delta_{ij} / \lambda_{t,i}$. Taking the squared norm squares each coefficient ($\lambda_{t,i}^2 a_{t,i}(Z)^2$) and multiplies by $1 / \lambda_{t,i}$, cancelling one power of $\lambda_{t,i}$:
   $$\alpha(Z) = \sum_{i=1}^\infty \frac{1}{\lambda_{t,i}} \left(\lambda_{t,i} a_{t,i}(Z)\right)^2 = \sum_{i=1}^\infty \lambda_{t,i} \, a_{t,i}(Z)^2$$

3. **What it actually measures:** A candidate set $Z$ gets a high score if its residuals are *both* large **and** strongly aligned with dominant eigenfunctions (large $\lambda_{t,i}$). If $Z$ has huge residuals that only align with tiny eigenvalues ($\lambda_{t,i} \approx 0$), the network can barely learn from them and $\alpha(Z)$ stays low. In the proof of **Corollary 1**, this simplifies to the quadratic form $\alpha(Z) = R_{\theta_t}(Z)^\top \Theta_t(Z) R_{\theta_t}(Z)$—literally the squared magnitude of the parameter gradient update induced by $Z$. **Theorem 1** proves that maximizing $\alpha(Z)$ directly lowers an upper bound on the PINN's generalization error:
   $$\mathbb{E}_{x\sim\mathcal{X}}[|\hat{u}_{\theta_\infty}(x) - u(x)|] \le c_1 \|R_{\theta_\infty}(S)\|_1 + c_2 \alpha(S)^{-1/2} + c_3$$

Plugging in the Nyström approximation from Part 2 gives the computable score:

$$\hat{\alpha}(Z) = \sum_{i=1}^p \hat{\lambda}_{t,i} \, \hat{a}_{t,i}(Z)^2 = \sum_{i=1}^p \tilde{\lambda}_{t,i}^{-1} \left( \tilde{v}_{t,i}^\top \Theta_t(Z_{\text{ref}}, Z) R_{\theta_t}(Z) \right)^2$$

## 4. From Scores to Point Selection: The PINNACLE Algorithm

Picking the exact subset $Z \subset Z_{\text{pool}}$ that maximizes $\hat{\alpha}(Z)$ is a hard combinatorial optimization problem. PINNACLE solves it approximately in an alternating **Selection $\leftrightarrow$ Training** loop using two variants:

* **PINNACLE-S (Sampling):** Computes the individual score $\hat{\alpha}(z)$ for every candidate in $Z_{\text{pool}}$, then samples a batch with probability proportional to $\hat{\alpha}(z)$. It favors high-impact points while using randomness for diversity, aligning cleanly with the i.i.d. assumptions of **Theorem 1**.
* **PINNACLE-K (K-Means++):** Maps every candidate point $z$ into a $p$-dimensional embedding vector:
  $$z \mapsto \left( \hat{\lambda}_{t,i}^{1/2} \hat{a}_{t,i}(z) \right)_{i=1}^p$$
  Running **K-Means++ initialization** in this space naturally picks points that have **high magnitude** (large convergence degree, stretched far from the origin along dominant eigenfunction axes) *and* **point in different directions** (avoiding redundant points).

To handle training dynamics and prevent forgetting:
1. **Dynamic re-computation:** During training, PINNACLE runs GD until either $T$ steps finish *or* the eNTK drifts too far from its initial value ($\|\overline{\Theta} - \Theta_{t'}(Z_{\text{pool}})\| \ge \delta \|\overline{\Theta}\|$ in Frobenius norm). When that happens, it pauses, recomputes the eNTK to account for kernel evolution, and selects a fresh batch.
2. **Point retention:** Instead of discarding 100% of old points each round (which causes catastrophic forgetting), PINNACLE randomly retains a fraction of the old points and fills the rest of the budget with newly selected ones.

In practice, on time-dependent PDEs like 1D Advection and 1D Burgers', PINNACLE automatically starts heavy on **IC points** and gradually shifts its budget toward **PDE and BC points**, propagating outward from the initial boundary like a built-in causal learner—without manual loss-weighting heuristics.

## 5. Pros and Cons of PINNACLE

### Pros
* **Joint optimization across point types:** First method to exploit cross-information between EXP, PDE, and IC/BC points, automatically balancing the collocation budget as training evolves.
* **Stronger theory and generalization:** Grounded in RKHS convergence bounds that tie the selection criterion directly to generalization error rather than residual magnitude heuristics.
* **Data and compute efficiency:** Achieves lower predictive errors (and recovers inverse parameters in 2D Navier-Stokes) with far fewer training points and faster wall-clock time to target loss than uniform, Hammersley, or RAD baselines.
* **Versatile:** Works out of the box for forward problems, inverse problems (including 3D unknown fields like Eikonal), and transfer learning with perturbed ICs.

### Cons
* **eNTK overhead:** Even with the Nyström approximation, computing Jacobians $\nabla_\theta F[\hat{u}_{\theta_t}]$ and periodically checking the kernel drift condition adds compute and implementation complexity compared to simple residual-based sampling (like RAD).
* **Pool-size sensitivity (PINNACLE-S):** Sampling proportional to $\hat{\alpha}(z)$ over a discrete pool means densely packed or duplicate points can skew selection probabilities (the authors use a pool $\sim 4\times$ the budget to balance this).
* **Soft-constraint / linearized regime assumptions:** Theory relies on a linearized/NTK-like regime and sufficiently wide networks with small learning rates; finite-width non-linearities require repeatedly re-estimating the kernel.
* **Extra hyperparameters:** Introduces additional knobs to tune—reference set size $p$, kernel drift threshold $\delta$, pool size, and the retention ratio of old points.

---

## Citation

> Lau, G. K. R., Hemachandra, A., Ng, S.-K., & Low, B. K. H. (2024). *PINNACLE: PINN Adaptive Collocation and Experimental Points Selection*. International Conference on Learning Representations (ICLR 2024). arXiv preprint [arXiv:2404.07662](https://arxiv.org/pdf/2404.07662). Code: [github.com/apivich-h/pinnacle](https://github.com/apivich-h/pinnacle)

```bibtex
@inproceedings{lau2024pinnacle,
  title     = {PINNACLE: PINN Adaptive Collocation and Experimental Points Selection},
  author    = {Lau, Gregory Kang Ruey and Hemachandra, Apivich and Ng, See-Kiong and Low, Bryan Kian Hsiang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
