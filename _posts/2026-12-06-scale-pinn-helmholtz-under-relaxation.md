---
layout: post
title: "Scale-PINN: Deriving Iterative Under-Relaxation and Helmholtz Filtering Inside the PINN Loss"
date: 2026-12-06
categories: [Scientific-ML, CFD, PINNs]
---

When training Physics-Informed Neural Networks (PINNs) on stiff PDEs like the incompressible Navier-Stokes equations, the biggest bottleneck isn't network expressivity—it is **optimization stiffness**. Standard PINNs evaluate residuals on noisy mini-batches and take un-damped gradient steps, causing high-frequency oscillations that trap the network in unphysical local minima.

In **[Scale-PINN](https://arxiv.org/abs/2602.19475)** (*Sequential Correction Algorithm for Learning Efficient PINN*, Chiu et al., 2026), the authors solve this by shifting focus away from exotic architectures and directly **redesigning the PDE loss function**. Rather than treating the loss purely as an error metric, they embed two classical CFD stabilization techniques—**iterative under-relaxation** and **implicit residual smoothing**—directly into the residual.

Here is the step-by-step mathematical and physical buildup of how this loss formulation works, illustrated through the steady-state incompressible Navier-Stokes equations.

---

## Step 1: The Inverse Helmholtz Operator as a Spatial Low-Pass Filter

In classical CFD (and turbulence modeling, such as Leray-$\alpha$ regularization), high-frequency spatial oscillations in a residual field $\mathcal{R}$ destabilize iterative solvers. To suppress these grid-scale or collocation-scale wiggles without destroying large-scale flow structures, we apply an **inverse Helmholtz convolution operator** $\Gamma_\alpha$:

$$\overline{\mathcal{R}} = \Gamma_\alpha * \mathcal{R} = (I - \alpha^2 \nabla^2)^{-1} \mathcal{R}$$

### Why this acts as a low-pass filter
Consider a Fourier mode $e^{i \mathbf{k} \cdot \mathbf{x}}$ with wavenumber magnitude $k = |\mathbf{k}|$. Applying the Laplacian gives $\nabla^2 e^{i \mathbf{k} \cdot \mathbf{x}} = -k^2 e^{i \mathbf{k} \cdot \mathbf{x}}$, so the operator scales each spatial frequency by:

$$\widehat{\Gamma_\alpha}(k) = \frac{1}{1 + \alpha^2 k^2}$$

* **Low wavenumbers ($k \to 0$, bulk flow & primary vortices):** $\widehat{\Gamma_\alpha}(k) \approx 1$. Macroscopic physics pass through untouched.
* **High wavenumbers ($k \gg 1/\alpha$, mini-batch noise & sharp gradient spikes):** $\widehat{\Gamma_\alpha}(k) \to 0$. High-frequency optimization noise is aggressively damped.

The hyperparameter $\alpha$ acts as a **filter length scale** controlling the cutoff wavenumber. However, directly computing $(I - \alpha^2 \nabla^2)^{-1}$ inside a mesh-free neural network would require solving a global linear system at every training step—which is computationally prohibitive.

---

## Step 2: Under-Relaxation Across Training Steps & Its Physical Meaning

To bypass inverting $(I - \alpha^2 \nabla^2)$ explicitly, Scale-PINN connects the smoothed residual to **iterative under-relaxation** (specifically, a damped Richardson iteration).

In classical iterative solvers, instead of jumping straight to the raw residual $\mathcal{R} = h - \mathcal{N}_\vartheta[u]$, we advance the solution from iteration $k-1$ to $k$ using an under-relaxed, smoothed update:

$$u^k - u^{k-1} = \tau_{sc} \, \overline{\mathcal{R}} = \tau_{sc} (I - \alpha^2 \nabla^2)^{-1} \mathcal{R}$$

where $\tau_{sc} > 0$ acts as an **inverse under-relaxation factor** (or pseudo-time step $\Delta \tau = \tau_{sc}$). Now, multiply both sides by the forward Helmholtz operator $\mathcal{P}_\alpha = (I - \alpha^2 \nabla^2)$ to eliminate the matrix inverse:

$$\frac{1}{\tau_{sc}} (I - \alpha^2 \nabla^2)\left(u^k - u^{k-1}\right) = \mathcal{R}$$

### What does $\mathcal{P}_\alpha (u^k - u^{k-1})$ mean physically?
Define the step-to-step velocity increment $\Delta \vec{u}^k = \vec{u}^k - \vec{u}^{k-1}$. Acting on this increment with $\frac{1}{\tau_{sc}}(I - \alpha^2 \nabla^2)$ introduces two distinct physical stabilizing mechanisms into the optimization trajectory:

1. **Pseudo-Transient Inertial Damping ($\frac{1}{\tau_{sc}} \Delta \vec{u}^k$):**
   This is mathematically identical to backward-Euler **pseudo-time stepping** ($\frac{\partial \vec{u}}{\partial \tau}$). It adds artificial inertia between optimization steps $k-1$ and $k$, preventing the network from making erratic, unphysical jumps when mini-batch gradients spike.
2. **Viscous Curvature Smoothing ($-\frac{\alpha^2}{\tau_{sc}} \nabla^2 \Delta \vec{u}^k$):**
   This penalizes sharp spatial curvature changes in the *update* between consecutive steps. If a gradient step tries to inject a jagged, high-frequency artifact into the velocity field, the Laplacian term resists that local curvature spike, forcing the network to evolve smoothly across the spatial domain.

Crucially, as training converges, $\vec{u}^k \to \vec{u}^{k-1}$, so **both terms vanish identically** ($\Delta \vec{u}^k \to 0$). Unlike artificial viscosity methods that permanently smear out boundary layers, this operator leaves the final converged physics completely unaltered.

---

## Step 3: Embedding the Correction Directly Into the Navier-Stokes Loss

Rearranging the identity from Step 2 gives the zero-residual condition at iteration $k$:

$$\underbrace{\mathcal{N}_\vartheta[f(\cdot; w^k)] - h(\cdot)}_{\text{Standard PDE Residual}} + \underbrace{\frac{1}{\tau_{sc}} (I - \alpha^2 \nabla^2)\left[ f(\cdot; w^k) - f(\cdot; w^{k-1}) \right]}_{\text{Sequential Correction Term}} = 0$$

Instead of modifying the optimizer or solving an inner linear system, we simply square this combined expression to form the **Sequential Corrected PDE Loss** ($\mathcal{L}_{\text{sc-pde}}^k$).

Let's apply this directly to the 2D steady-state incompressible Navier-Stokes equations:

$$\nabla \cdot \vec{u} = 0, \qquad (\vec{u} \cdot \nabla)\vec{u} = \frac{1}{Re}\nabla^2 \vec{u} - \nabla p$$

### 1. Momentum Equations ($x$ and $y$ components)
Setting the filter scaling via $\alpha^2 = \tau_{sc} \frac{\gamma_{uv}}{\tau_\alpha}$ with $\gamma_{uv} = \frac{1}{Re}$ (matching the physical kinematic viscosity scale), the $x$-momentum loss becomes:

$$\mathcal{L}_{\text{sc-pde}(Mu)}^k = \left\| \underbrace{u^k \frac{\partial u^k}{\partial x} + v^k \frac{\partial u^k}{\partial y} - \frac{1}{Re}\nabla^2 u^k + \frac{\partial p^k}{\partial x}}_{\text{Standard } x\text{-Momentum Residual}} + \mathcal{S}_{Mu} \right\|_{L^2(\Omega)}^2$$

where the sequential correction term $\mathcal{S}_{Mu}$ is:

$$\mathcal{S}_{Mu} = \underbrace{\frac{1}{\tau_{sc}}(u^k - u^{k-1})}_{\text{Under-relaxation / pseudo-time}} - \underbrace{\frac{1}{Re \cdot \tau_\alpha}\left( \nabla^2 u^k - \nabla^2 u^{k-1} \right)}_{\text{Helmholtz curvature smoothing}}$$

*(An identical structure $\mathcal{S}_{Mv}$ is added to the $y$-momentum residual.)*

Notice how cheap this is to compute: $\nabla^2 u^k$ is **already computed** for the viscous diffusion term in the standard PDE residual! We only need to store the previous iteration's weights $w^{k-1}$ and evaluate $u^{k-1}$ and $\nabla^2 u^{k-1}$ on the current mini-batch.

### 2. Continuity Equation (Pressure-Velocity Coupling)
In incompressible flows, pressure $p$ does not appear in $\nabla \cdot \vec{u} = 0$, creating a notorious saddle-point stiffness during PINN optimization. Applying the first-order sequential correction ($\alpha = 0$) to pressure yields the modified continuity loss:

$$\mathcal{L}_{\text{sc-pde}(Cn)}^k = \left\| \underbrace{\frac{\partial u^k}{\partial x} + \frac{\partial v^k}{\partial y}}_{\text{Divergence-Free Constraint}} + \underbrace{\frac{1}{\tau_{sc}}(p^k - p^{k-1})}_{\text{Pseudo-compressibility coupling}} \right\|_{L^2(\Omega)}^2$$

Physically, $\frac{1}{\tau_{sc}}(p^k - p^{k-1})$ acts just like **Chorin's artificial compressibility** ($\frac{\partial p}{\partial \tau} + c^2 \nabla \cdot \vec{u} = 0$): local mass imbalance ($\nabla \cdot \vec{u} \neq 0$) directly drives a pressure correction between steps $k-1$ and $k$, tightly locking velocity and pressure together without needing staggered grids or Schur-complement solvers.

### 3. Complete Training Objective
Combining the three physics residuals with boundary conditions gives the full Scale-PINN loss at step $k$:

$$\mathcal{L}_{\text{sc}}(w^k) = \mathcal{L}_{\text{sc-pde}(Mu)}^k + \mathcal{L}_{\text{sc-pde}(Mv)}^k + \mathcal{L}_{\text{sc-pde}(Cn)}^k + \lambda_{bc}\mathcal{L}_{bc}^k$$

---

## Why This Matters

By recognizing that **gradient descent on a PDE residual is itself an iterative solver**, Scale-PINN imports decades of numerical linear algebra into deep learning with almost zero overhead:

* **No Matrix Inversion:** Multiplying by $(I - \alpha^2 \nabla^2)$ avoids solving a Helmholtz system while still enforcing low-pass wavenumber filtering.
* **No Permanent Numerical Diffusion:** Because $\mathcal{S}_{Mu}, \mathcal{S}_{Mv}, \mathcal{S}_{Cn} \to 0$ as $w^k \to w^{k-1}$, the converged neural network satisfies the exact continuous Navier-Stokes equations.
* **Dramatic Speedup:** Using standard Adam and a small batch size of 400 on a single RTX 3090, lid-driven cavity flow at $Re = 3200$ converges from scratch in **~90 seconds** (compared to 12–15 hours for curriculum-trained architectures like PirateNets) and scales all the way to $Re = 20,000$ in **~6.3 minutes**.

---

### Reference
* Chiu, P.-H., Wong, J. C., Ooi, C. C., Wei, C., Fan, Y., & Ong, Y.-S. (2026). *Scale-PINN: Learning Efficient Physics-Informed Neural Networks Through Sequential Correction*. [arXiv:2602.19475](https://arxiv.org/abs/2602.19475) | [GitHub Repository](https://github.com/chiuph/SCALE-PINN)
