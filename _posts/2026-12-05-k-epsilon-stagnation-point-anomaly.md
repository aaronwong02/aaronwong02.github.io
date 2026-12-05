---
layout: post
title: "From Boussinesq’s Hypothesis to the k-ε Stagnation Anomaly"
date: 2026-12-05
---

If you have ever run a standard $k\text{-}\varepsilon$ turbulence model on an airfoil, a blunt building, or an impinging jet, you have probably seen a strange phenomenon: a massive, unphysical spike in turbulent kinetic energy ($k$) right at the stagnation point where the flow hits the nose.

In Computational Fluid Dynamics (CFD), this is known as the **stagnation point anomaly** (or Kato–Launder anomaly). To understand why it happens—and how to fix it—we have to trace it all the way back to the foundation of RANS modeling: the Boussinesq eddy viscosity hypothesis.

## Step 1: Deriving the Boussinesq Eddy Viscosity Hypothesis

When we time-average the Navier-Stokes equations (RANS), we get an extra unknown term called the Reynolds stress tensor, $-\rho \overline{u'_i u'_j}$, which represents how turbulent velocity fluctuations transport momentum.

Joseph Boussinesq directly modeled his eddy viscosity hypothesis in 1877 on Newton's law of viscosity (and kinetic gas theory). He noticed a striking physical parallel between how microscopic molecules transfer momentum in laminar flow and how macroscopic eddies mix momentum in turbulent flow:

### The Analogy: Molecular Viscosity vs. Eddy Viscosity

* **Newton's Law of Viscosity (Molecular):** In laminar flow, individual molecules collide randomly across velocity gradients, creating a viscous shear stress proportional to the strain rate:
  $$\tau_{ij}^{\text{viscous}} = 2\mu S_{ij}$$

* **Boussinesq's Hypothesis (Turbulent):** Boussinesq proposed that chaotic swirling eddies act like giant "super-molecules," transferring momentum across mean velocity gradients in the exact same linear way:
  $$\tau_{ij}^{\text{Reynolds}} = -\rho \overline{u'_i u'_j} = 2\mu_t S_{ij} - \frac{2}{3}\rho k\delta_{ij}$$

### The Catch: Fluid Property vs. Flow Property

While the mathematical form mimics Newton's law of viscosity, Boussinesq recognized one critical difference:

* **Molecular viscosity ($\mu$)** is an intrinsic property of the fluid (water, air, oil) determined by temperature and pressure.
* **Eddy viscosity ($\mu_t$)** is a property of the flow itself—it changes from point to point depending on the size and speed of the local turbulent eddies.


In 1877, Joseph Boussinesq proposed a simple analogy: just as molecular viscosity ($\mu$) resists fluid deformation via viscous stresses proportional to the mean strain rate, turbulent eddies act like a macroscopic "eddy viscosity" ($\mu_t$) that mixes momentum proportionally to the mean strain-rate tensor ($S_{ij}$):

$$-\rho \overline{u'_i u'_j} \propto 2\mu_t S_{ij}$$

where the mean strain-rate tensor is defined as:

$$S_{ij} = \frac{1}{2}\left(\frac{\partial U_i}{\partial x_j} + \frac{\partial U_j}{\partial x_i}\right)$$

## Step 2: Why We Must Subtract $-\frac{2}{3} \rho k \delta_{ij}$

If we stop at $$-\rho \overline{u'_i u'_j} = 2 \mu_t S_{ij} = \mu_t\left(\frac{\partial U_i}{\partial x_j} + \frac{\partial U_j}{\partial x_i}\right)$$, the equation breaks both a fundamental mathematical identity and basic turbulence physics. Written out as a $3 \times 3$ matrix, this incomplete equation looks like:

$$-\rho \begin{bmatrix} \overline{u'^2} & \overline{u'v'} & \overline{u'w'} \\ \overline{v'u'} & \overline{v'^2} & \overline{v'w'} \\ \overline{w'u'} & \overline{w'v'} & \overline{w'^2} \end{bmatrix} \stackrel{?}{=} 2\mu_t \begin{bmatrix} S_{xx} & S_{xy} & S_{xz} \\ S_{yx} & S_{yy} & S_{yz} \\ S_{zx} & S_{zy} & S_{zz} \end{bmatrix}$$

### 1. The Mathematical Contradiction (Trace Mismatch)
Let's take the **trace** (the sum of the main diagonal entries, setting $i = j = 1, 2, 3$) of both matrices:

* **Right-hand side (Modeled Strain Diagonal):**
  $$\text{Trace}_{\text{RHS}} = 2\mu_t \left(S_{xx} + S_{yy} + S_{zz}\right) = 2\mu_t \left(\frac{\partial U_1}{\partial x_1} + \frac{\partial U_2}{\partial x_2} + \frac{\partial U_3}{\partial x_3}\right) = 2\mu_t (\nabla \cdot \mathbf{U})$$
  For an incompressible flow, continuity dictates that $\nabla \cdot \mathbf{U} = 0$, so the diagonal terms sum to **$0$**.

* **Left-hand side (True Reynolds Stress Trace & TKE Definition):**
  By definition, turbulent kinetic energy is half the trace of the velocity fluctuation covariance tensor:
  $$k = \frac{1}{2}\overline{u'_i u'_i} = \frac{1}{2}\left(\overline{u'^2} + \overline{v'^2} + \overline{w'^2}\right)$$
  Multiplying by $-2\rho$ shows that the true trace of the Reynolds stress tensor must equal **$-2\rho k$**:
  $$\text{Trace}_{\text{LHS}} = -\rho \left(\overline{u'^2} + \overline{v'^2} + \overline{w'^2}\right) = -2\rho k$$

Comparing both sides gives an impossible contradiction: **$-2\rho k = 0$**, which would mean turbulent fluctuations cannot exist!

### 2. Why This Matters Physically
In real flows—especially near-isotropic turbulence or regions with weak mean velocity gradients—the normal stresses ($\overline{u'^2}, \overline{v'^2}, \overline{w'^2}$) are large and positive even when mean strain rates ($\frac{\partial U_i}{\partial x_i}$) are near zero. Without an isotropic diagonal term, the model falsely predicts zero normal stress in uniform or weakly strained flows.

### 3. Restoring the Trace: Where $-\frac{2}{3}\rho k \delta_{ij}$ Comes From
To restore the missing trace ($-2\rho k$) without favoring any coordinate axis, we divide that isotropic normal stress equally across all **3 spatial dimensions** ($x, y, z$) using the Kronecker delta ($\delta_{ij}$):

$$\text{Isotropic Normal Stress per Direction} = \frac{-2\rho k}{3} = -\frac{2}{3}\rho k$$

Adding this back gives the complete Boussinesq hypothesis:

$$-\rho \overline{u'_i u'_j} = \underbrace{2\mu_t S_{ij}}_{\text{Anisotropic (Deviatoric) Part}} - \underbrace{\frac{2}{3}\rho k \delta_{ij}}_{\text{Isotropic (Turbulent Pressure) Part}}$$

* **Trace check:** Taking the trace of this complete modeled tensor ($\delta_{ii} = 1 + 1 + 1 = 3$) gives $0 - \frac{2}{3}\rho k (3) = -2\rho k$, matching the true Reynolds stress trace on the left-hand side identically.
* **Why it acts like a pressure term:** In the RANS momentum equations, taking the divergence of a diagonal Kronecker-delta term produces a pure gradient:
  $$\frac{\partial}{\partial x_j}\left(-\frac{2}{3}\rho k \delta_{ij}\right) = -\frac{\partial}{\partial x_i}\left(\frac{2}{3}\rho k\right)$$
  Mathematically, this behaves identically to static pressure ($-\frac{\partial P}{\partial x_i}$), which is why CFD solvers lump it directly into a "modified pressure" ($P^* = P + \frac{2}{3}\rho k$).


## Step 3: Splitting the Hypothesis — Anisotropic vs. Isotropic Parts

To see why the front and back halves of the Boussinesq equation play two completely different physical roles, let's expand the full $3 \times 3$ Reynolds stress tensor ($-\rho \overline{u'_i u'_j}$) into its individual matrix components:

$$-\rho \begin{bmatrix} \overline{u'^2} & \overline{u'v'} & \overline{u'w'} \\ \overline{v'u'} & \overline{v'^2} & \overline{v'w'} \\ \overline{w'u'} & \overline{w'v'} & \overline{w'^2} \end{bmatrix} = \underbrace{2\mu_t \begin{bmatrix} S_{xx} & S_{xy} & S_{xz} \\ S_{yx} & S_{yy} & S_{yz} \\ S_{zx} & S_{zy} & S_{zz} \end{bmatrix}}_{\text{Front: Anisotropic (Deviatoric) Part}} - \underbrace{\frac{2}{3}\rho k \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}}_{\text{Back: Isotropic Part}}$$

Looking at each matrix entry side by side makes the physics crystal clear:

### 1. Why the Front Matrix ($$2\mu_t S_{ij}$$) is Anisotropic
* **Every entry can be different:** Because the flow stretches and shears at different rates in different directions ($S_{xx} \neq S_{yy} \neq S_{zz}$, and shear terms like $S_{xy} \neq 0$), each component of this matrix takes a different value. That directional dependence is the literal definition of **anisotropy**.
* **Diagonal vs. Off-Diagonal roles:**
  * The **off-diagonal terms** ($2\mu_t S_{xy}, 2\mu_t S_{xz}, \dots$) create **turbulent shear stresses** ($-\rho\overline{u'v'}$), which bend and twist the fluid layers.
  * The **diagonal terms** ($2\mu_t S_{xx}, 2\mu_t S_{yy}, 2\mu_t S_{zz}$) stretch or compress the normal stresses along $x$, $y$, and $z$.
* **Zero net energy change:** Because continuity forces the diagonal sum to be zero ($S_{xx} + S_{yy} + S_{zz} = 0$), this matrix only *redistributes* turbulent energy from one direction to another without changing the total kinetic energy $k$.

### 2. Why the Back Matrix ($$-\frac{2}{3}\rho k \delta_{ij}$$) is Isotropic
* **Identical in every direction:** Multiplying $-\frac{2}{3}\rho k$ by the Kronecker delta ($\delta_{ij}$) puts the exact same value ($-\frac{2}{3}\rho k$) on all three diagonal entries ($xx, yy, zz$) and $0$ everywhere off the diagonal:
  $$\begin{bmatrix} -\frac{2}{3}\rho k & 0 & 0 \\ 0 & -\frac{2}{3}\rho k & 0 \\ 0 & 0 & -\frac{2}{3}\rho k \end{bmatrix}$$
* **Acts like a uniform "turbulent pressure":** Because the diagonal entries are identical regardless of how you rotate your coordinate axes, this term is **isotropic** (direction-independent) and contributes **zero shear stress** ($\overline{u'v'} = 0$).
* **Purely spherical turbulence at rest:** If there is no mean velocity gradient ($S_{ij} = 0$), the front matrix vanishes completely, leaving $\overline{u'^2} = \overline{v'^2} = \overline{w'^2} = \frac{2}{3}k$—meaning Boussinesq assumes unstrained turbulence is an equal, spherical ball of fluctuations in all three directions.

Looking closely at the complete Boussinesq equation, the front and back halves play two completely different physical roles:

1. **The Front Part ($2\mu_t S_{ij}$) — The Anisotropic (Deviatoric) Part:**
   * "Anisotropic" means direction-dependent. This term stretches and shears the turbulence differently depending on the local flow gradients ($S_{ij}$).
   * Because its trace is zero in incompressible flow, it redistributes directional stresses without changing the total turbulent kinetic energy $k$.

2. **The Latter Part ($-\frac{2}{3}\rho k \delta_{ij}$) — The Isotropic Part:**
   * "Isotropic" means identical in all directions. Because $\delta_{ij}$ is the identity matrix ($1$s on the diagonal, $0$s off-diagonal), this term applies an equal "turbulent pressure" ($\frac{2}{3}\rho k$) in the $x$, $y$, and $z$ directions.
   * By itself, if there is no mean strain ($S_{ij} = 0$), Boussinesq assumes turbulence is purely spherical and equal in every direction: $\overline{u'^2} = \overline{v'^2} = \overline{w'^2} = \frac{2}{3}k$.

## Step 4: The Stagnation Point Anomaly (Normal Stress Matrix Breakdown)

Now let's see what happens when flow approaches a 2D stagnation point along the $x$-axis (moving toward a wall at $x = 0$, slowing down in $x$ and spreading out in $y$).

In incompressible flow near a stagnation point:
* The flow decelerates in $x$: $\frac{\partial U}{\partial x} = -a$ (where $a > 0$ is the strain rate).
* By continuity ($\frac{\partial U}{\partial x} + \frac{\partial V}{\partial y} = 0$), the flow accelerates outward in $y$: $\frac{\partial V}{\partial y} = +a$.
* There is zero shear along the stagnation centerline ($\frac{\partial U}{\partial y} = \frac{\partial V}{\partial x} = 0$).

Let's plug this into our normal stress matrix ($\overline{u'_i u'_j}$) using the Boussinesq hypothesis:

$$\begin{bmatrix} \overline{u'^2} & \overline{u'v'} \\ \overline{u'v'} & \overline{v'^2} \end{bmatrix} = \begin{bmatrix} \frac{2}{3}k - 2\nu_t \frac{\partial U}{\partial x} & 0 \\ 0 & \frac{2}{3}k - 2\nu_t \frac{\partial V}{\partial y} \end{bmatrix} = \begin{bmatrix} \frac{2}{3}k + 2\nu_t a & 0 \\ 0 & \frac{2}{3}k - 2\nu_t a \end{bmatrix}$$

Look at the two diagonal normal stresses:
* $\overline{u'^2} = \frac{2}{3}k + 2\nu_t a$ *(artificially inflated)*
* $\overline{v'^2} = \frac{2}{3}k - 2\nu_t a$ *(artificially shrunk—can even become negative, which is physically impossible for a squared velocity!)*

### Why $k$ Explodes ($P_k$ Runaway)

Now plug these Boussinesq normal stresses into the exact turbulent kinetic energy production equation ($P_k$):

$$P_k = -\overline{u'_i u'_j}\frac{\partial U_i}{\partial x_j} = -\left(\overline{u'^2}\frac{\partial U}{\partial x} + \overline{v'^2}\frac{\partial V}{\partial y}\right)$$

Substitute $\frac{\partial U}{\partial x} = -a$, $\frac{\partial V}{\partial y} = +a$, and our Boussinesq normal stresses:

$$P_k = -\left[\left(\frac{2}{3}k + 2\nu_t a\right)(-a) + \left(\frac{2}{3}k - 2\nu_t a\right)(+a)\right]$$

Notice how the isotropic $\frac{2}{3}k$ terms cancel out ($\frac{2}{3}ka - \frac{2}{3}ka = 0$), while the anisotropic strain terms add together:

$$P_k = 4\nu_t a^2 = 2\nu_t S_{ij} S_{ij}$$

To see why $k$ grows faster than $\varepsilon$ can dissipate it, substitute the standard eddy viscosity definition ($$\nu_t = C_\mu \frac{k^2}{\varepsilon}$$) into both transport equations:
1. **Net source in the $k$-equation (Production minus Dissipation):**
   $$\frac{Dk}{Dt} \sim P_k - \varepsilon = 4 C_\mu \frac{k^2}{\varepsilon} a^2 - \varepsilon$$

2. **Net source in the $\varepsilon$-equation (Expanding $P_\varepsilon$ step by step):**
   In the standard $\varepsilon$-equation, the production of dissipation ($P_\varepsilon$) is modeled by scaling $P_k$ with the inverse turbulent time scale ($\frac{\varepsilon}{k}$):
   $$P_\varepsilon = C_{\varepsilon 1} \frac{\varepsilon}{k} P_k = C_{\varepsilon 1} \frac{\varepsilon}{k} \left(4 C_\mu \frac{k^2}{\varepsilon} a^2\right) = 4 C_{\varepsilon 1} C_\mu k a^2$$
   Putting $P_\varepsilon$ together with the destruction term gives the full $\varepsilon$-source:
   $$\frac{D\varepsilon}{Dt} \sim P_\varepsilon - C_{\varepsilon 2} \frac{\varepsilon^2}{k} = 4 C_{\varepsilon 1} C_\mu k a^2 - C_{\varepsilon 2} \frac{\varepsilon^2}{k}$$


In real physics, a stagnation point has irrotational straining (pure stretching/compression with zero rotation $\Omega_{ij} = 0$), which generates very little turbulence. Because Boussinesq ties normal stress anisotropy linearly to strain rate ($S_{ij}$), $P_k$ scales with $S^2$ (strain squared). As $k$ grows, $\nu_t \propto k^2/\varepsilon$ grows, which makes $P_k$ grow even faster—creating a runaway feedback loop that floods the stagnation region with fake turbulence.

## Step 5: Adding True Anisotropy (How CFD Fixes the Anomaly)

To fix the stagnation anomaly, CFD models break away from the linear Boussinesq assumption by introducing non-linear anisotropy or rotational awareness into the Reynolds stress tensor:

$$\overline{u'_i u'_j} = \frac{2}{3}k \delta_{ij} - 2\nu_t S_{ij} + \underbrace{a_{ij}^{\text{non-linear}}}_{\text{True Anisotropy}}$$

Modern RANS models handle this in three common ways:

1. **Kato–Launder Modification (Replacing $S^2$ with $S\Omega$):**
   * Instead of computing production as $P_k = \nu_t S^2$, Kato and Launder proposed $P_k = \nu_t S \Omega$, where $\Omega$ is the vorticity (rotation) rate.
   * In boundary layers (simple shear), $S \approx \Omega$, so nothing changes. At a stagnation point, $\Omega = 0$, immediately shutting off the fake turbulence spike.

2. **Realizability Limiters (Durbin / Realizable $k\text{-}\varepsilon$):**
   * By enforcing mathematical "realizability" constraints (ensuring normal stresses $\overline{u'^2} \ge 0$ never go negative), the eddy viscosity coefficient $C_\mu$ automatically shrinks whenever strain rates ($S$) become huge, capping $P_k$.

3. **Non-Linear Eddy Viscosity & Reynolds Stress Models (RSM):**
   * Adding quadratic combinations of strain ($S_{ij}$) and rotation ($\Omega_{ij}$) tensors—or solving separate transport equations for each Reynolds stress component in RSM—allows the normal stresses to respond accurately to streamline curvature and irrotational strain without blowing up.
