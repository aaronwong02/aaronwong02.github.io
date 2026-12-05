---
layout: post
title: "Why Streamfunctions Shine in 2D PINNs—And Why They Fall Flat in 3D"
date: 2026-12-05
---

<script>
  window.MathJax = {
    tex: {
      inlineMath: [['$', '$'], ['\\(', '\\)']],
      displayMath: [['$$', '$$'], ['\\[', '\\]']]
    }
  };
</script>
<script id="MathJax-script" async src="https://jsdelivr.net"></script>

If you have ever trained a Physics-Informed Neural Network (PINN) to solve the incompressible Navier-Stokes equations without labeled data, you have probably run into the same headache: mass conservation.

In a standard PINN, the neural network directly predicts velocity and pressure—$(u, v, p)$ in 2D, or $(u, v, w, p)$ in 3D—and we add the continuity equation ($\nabla \cdot \mathbf{v} = 0$) as a penalty term in the loss function. Because it is only a "soft" constraint, the network almost always leaves behind small, non-zero continuity residuals. Fluid subtly appears out of nowhere or vanishes into thin air.

To fix this, there is a classic trick from fluid mechanics: instead of predicting velocity directly, have the network predict a streamfunction ($\psi$) in 2D, or a vector potential ($\mathbf{\Psi}$) in 3D, and take its curl via automatic differentiation:

$$\mathbf{v} = \nabla \times \mathbf{\Psi}$$

Because the divergence of a curl is mathematically guaranteed to be zero ($\nabla \cdot (\nabla \times \mathbf{\Psi}) \equiv 0$), this enforces mass conservation to machine precision by construction. You don't even need to include the continuity equation in your loss function.

On paper, this sounds like a silver bullet. In practice, researchers love using it in 2D, yet almost universally avoid it in 3D. Why does a technique that works so elegantly in two dimensions lose its appeal when you add a third?

## Why the 2D Streamfunction is a Cheat Code

In two dimensions, replacing $(u, v)$ with a scalar streamfunction $\psi(x, y)$ gives you a massive return on investment:

1. **Fewer Network Outputs:** Instead of predicting three fields $(u, v, p)$, your network only predicts two: $(\psi, p)$.
2. **Exact Continuity for Free:** By defining $u = \frac{\partial \psi}{\partial y}$ and $v = -\frac{\partial \psi}{\partial x}$, mixed partial derivatives cancel out automatically ($\frac{\partial^2 \psi}{\partial x \partial y} - \frac{\partial^2 \psi}{\partial y \partial x} = 0$). You drop the continuity PDE completely and only train on the two momentum equations.
3. **Clean Boundary Conditions:** Solid walls and symmetry lines in 2D are simply lines of constant $\psi$, making boundary conditions intuitive and easy to enforce.

Even though calculating the viscous term ($\nu \nabla^2 \mathbf{v}$) requires third-order derivatives of $\psi$, the computational cost in 2D is modest enough that the accuracy and stability gains are well worth it.

## Why 3D Vector Potentials Defeat the Purpose

When you scale this exact same idea up to 3D using a vector potential $\mathbf{\Psi} = (\Psi_x, \Psi_y, \Psi_z)$, the math still guarantees $\nabla \cdot \mathbf{v} = 0$—and you still get to drop the continuity equation from your loss function. However, four major bottlenecks completely wipe out the practical benefits:

### 1. Zero Reduction in Network Outputs
In 2D, you traded two velocity components for one scalar. In 3D, you trade three velocity components $(u, v, w)$ for three vector potential components $(\Psi_x, \Psi_y, \Psi_z)$. Your neural network still has to output four variables $(\Psi_x, \Psi_y, \Psi_z, p)$, meaning you save zero model capacity while adding extra differentiation steps just to recover velocity.

### 2. The 3rd-Order Autodiff Explosion
Because velocity is already a first derivative of $\mathbf{\Psi}$, computing the viscous diffusion term ($\nu \nabla^2 \mathbf{v}$) in the Navier-Stokes momentum equations requires third-order mixed partial derivatives across three spatial dimensions. In backward-mode automatic differentiation (like PyTorch or JAX), building and backpropagating through 3rd-order computational graphs in 3D explodes in memory usage and slows down training by 3x to 5x compared to standard primitive variables.

### 3. Gauge Freedom (Non-Uniqueness Hurts Training)
In 2D, two streamfunctions produce the same velocity field only if they differ by a simple constant ($\psi_2 = \psi_1 + C$). In 3D, you have gauge freedom: you can add the gradient of any arbitrary scalar function $\phi(x, y, z)$ to $\mathbf{\Psi}$ and get the exact same velocity field, because the curl of a gradient is always zero:

$$\nabla \times (\mathbf{\Psi} + \nabla \phi) = \nabla \times \mathbf{\Psi}$$

Because infinitely many $\mathbf{\Psi}$ fields map to the exact same physical flow, the optimizer has to navigate flat "null-space" directions where $\mathbf{\Psi}$ drifts wildly without improving the physics loss. To fix this, you have to add a Coulomb gauge condition ($\nabla \cdot \mathbf{\Psi} = 0$) to the loss function—ironically bringing back the exact divergence term you were trying to eliminate!

### 4. Messy 3D Boundary Conditions
In 3D, a solid wall is no longer a simple contour where $\Psi = \text{const}$. Prescribing an inlet velocity profile or a no-slip wall requires matching $\nabla \times \mathbf{\Psi} = \mathbf{v}_{\text{boundary}}$, which couples all three $\Psi$ components together through spatial derivatives and makes loss balancing far more fragile.

## Quick Comparison: 2D vs. 3D Potential Formulations

| Feature | 2D Streamfunction ($\psi, p$) | 3D Vector Potential ($\Psi_x, \Psi_y, \Psi_z, p$) |
| :--- | :--- | :--- |
| **Network Outputs** | 2 (down from 3) | 4 (no reduction from $u, v, w, p$) |
| **Continuity Loss** | Omitted (exact by construction) | Omitted (exact by construction) |
| **Max Derivative Order** | 3rd-order (manageable in 2D) | 3rd-order across 3D (very slow & memory-heavy) |
| **Solution Uniqueness** | Unique up to a constant | Non-unique (requires gauge fixing) |

## What to Do Instead in 3D PINNs

If you are building a 3D incompressible Navier-Stokes PINN, the consensus in modern scientific machine learning is to stick with the primitive variables $(u, v, w, p)$ and enforce continuity through better optimization rather than potential formulations:

* **Use Adaptive Loss Weighting:** Techniques like Residual-Based Attention (RBA) or Neural Tangent Kernel (NTK) weighting dynamically boost the penalty on $\nabla \cdot \mathbf{v} = 0$ whenever continuity errors lag behind the momentum equations.
* **Upgrade Your Architecture:** Using Fourier feature embeddings or modified MLP architectures (like PirateNets) helps the network capture sharp velocity gradients cleanly without needing third-order derivatives.

## The Takeaway

In 2D, the streamfunction is a genuine shortcut: fewer outputs, exact mass conservation, and cleaner physics. In 3D, the vector potential trades a soft continuity residual for 3rd-order autodiff bottlenecks, gauge ambiguity, and coupled boundary conditions—making standard primitive variables the clear winner.
