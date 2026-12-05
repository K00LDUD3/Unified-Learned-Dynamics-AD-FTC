# Parallel-Space Modeling for Actuator Fault Detection and Compensation in Nonlinear Feedback Systems

Study Project Report

PDF version: [project_report.pdf](project_report.pdf)

---

## Contents

1. [Introduction and Problem Setting](#1-introduction-and-problem-setting)
   - [1.1 General Physical System Description](#11-general-physical-system-description)
2. [Quantitative Evaluation Metrics and Formulas](#2-quantitative-evaluation-metrics-and-formulas)
   - [2.1 Post-Fault Tracking Error (RMS)](#21-post-fault-tracking-error-rms)
   - [2.2 Control Energy](#22-control-energy)
   - [2.3 Control Input Total Variation (TV)](#23-control-input-total-variation-tv)
   - [2.4 Detection Latency, Isolation Rate, and False Alarm Rate](#24-detection-latency-isolation-rate-and-false-alarm-rate)
   - [2.5 Effectiveness Estimation Error (MAE)](#25-effectiveness-estimation-error-mae)
   - [2.6 Attainable Moment Set Authority Margin](#26-attainable-moment-set-authority-margin)
   - [2.7 Maximal Lyapunov Exponent](#27-maximal-lyapunov-exponent)
   - [2.8 Menck Basin Stability and Crash Rate](#28-menck-basin-stability-and-crash-rate)
   - [2.9 Computational Footprint Sanity Check](#29-computational-footprint-sanity-check)
3. [Roadmap and Evolution Across Versions](#3-roadmap-and-evolution-across-versions)
   - [3.1 Stage 1: Overactuation Analysis and Dense Koopman Lifting (SCAKD)](#31-stage-1-overactuation-analysis-and-dense-koopman-lifting-scakd)
   - [3.2 Stage 2: Structured Spectral Parallel Space (PS-NLD Version 1)](#32-stage-2-structured-spectral-parallel-space-ps-nld-version-1)
   - [3.3 Stage 3: Smooth Defect Pullback and Denoised Contraction (PS-NLD Version 2)](#33-stage-3-smooth-defect-pullback-and-denoised-contraction-ps-nld-version-2)
   - [3.4 Stage 4: Multi-System Stress Testing, Collinearity, and Persistence Calibration](#34-stage-4-multi-system-stress-testing-collinearity-and-persistence-calibration)
   - [3.5 Stage 5: Partial-State Sensing Without Velocity Sensors (Class B v1 to v2)](#35-stage-5-partial-state-sensing-without-velocity-sensors-class-b-v1-to-v2)
4. [Mathematical Formulation and Analytical Bridges](#4-mathematical-formulation-and-analytical-bridges)
   - [4.1 Why Overactuation Matters and Where Identifiability Stops](#41-why-overactuation-matters-and-where-identifiability-stops)
   - [4.2 Parallel-Space Structure and Class A vs. Class B Mappings](#42-parallel-space-structure-and-class-a-vs-class-b-mappings)
   - [4.3 Preventing Mode Collapse During Offline Training](#43-preventing-mode-collapse-during-offline-training)
   - [4.4 Spectral Isostable Lyapunov Energy](#44-spectral-isostable-lyapunov-energy)
   - [4.5 Decoupled Observer and Zero-Bias Proximal Fisher Estimator](#45-decoupled-observer-and-zero-bias-proximal-fisher-estimator)
   - [4.6 Suppression of Degradation-Induced Period-Doubling Cascades](#46-suppression-of-degradation-induced-period-doubling-cascades)
   - [4.7 Smooth Defect Pullback and Non-Affine Cancellation (Version 2)](#47-smooth-defect-pullback-and-non-affine-cancellation-version-2)
5. [Test Systems and Baseline Controllers](#5-test-systems-and-baseline-controllers)
   - [5.1 Governing Equations of the Six Main Systems](#51-governing-equations-of-the-six-main-systems)
   - [5.2 Baseline Controllers Compared](#52-baseline-controllers-compared)
6. [Experimental Results and Analysis](#6-experimental-results-and-analysis)
   - [6.1 Spectral Discovery and Chaos Suppression (Systems 1 and 3)](#61-spectral-discovery-and-chaos-suppression-systems-1-and-3)
   - [6.2 Basin Stability and Smoothness Trade-Offs (Systems 1 and 2)](#62-basin-stability-and-smoothness-trade-offs-systems-1-and-2)
   - [6.3 Higher-Dimensional Spacecraft, Rotating-Thrust Craft, and Non-Affine Oscillator (Systems 4, 5, and 6)](#63-higher-dimensional-spacecraft-rotating-thrust-craft-and-non-affine-oscillator-systems-4-5-and-6)
   - [6.4 Position-Only Sensing Without Velocity Probes (Class B Magnetic Bearing)](#64-position-only-sensing-without-velocity-probes-class-b-magnetic-bearing)
   - [6.5 Controlled Assumption-Breaking Boundary Probes (System 7)](#65-controlled-assumption-breaking-boundary-probes-system-7)
   - [6.6 Cross-System Summary](#66-cross-system-summary)
7. [Limitations, Conclusion, and Future Work](#7-limitations-conclusion-and-future-work)
   - [7.1 Observed Boundaries and Limitations](#71-observed-boundaries-and-limitations)
   - [7.2 Conclusion](#72-conclusion)
   - [7.3 Future Work](#73-future-work)
8. [Software Stack and Reproducibility](#8-software-stack-and-reproducibility)
9. [References](#9-references)

---

## 1. Introduction and Problem Setting

Many physical feedback systems rely on multiple actuators working together to hold a desired state or trajectory. Examples include electromagnetic coils supporting a spinning rotor, reaction wheels orienting a spacecraft, and thrust units stabilizing a hovering craft. In normal operation, a nominal feedback controller keeps the system close to its reference trajectory. When one or more actuators lose effectiveness over time, the nominal feedback loop initially hides the degradation by pushing the remaining actuators harder. Once actuator limits are reached or directional stiffness becomes unbalanced, the system can abruptly lose tracking accuracy, enter chaotic oscillations, or collide with a physical boundary.

This report documents a data-driven framework developed to detect actuator loss of effectiveness, identify which specific channel degraded, and redistribute control commands in continuous time without replacing the existing nominal controller. All models were trained offline using only noisy measurements collected from healthy operation. Neither analytical plant equations nor fault-labeled training examples were provided to the learned models. As a lightweight sanity check, every trained model was kept compact (25 to 41 KB) and evaluated in pure NumPy on a standard CPU without requiring a GPU during closed-loop execution. All source code and reproducible experiment scripts are hosted alongside this report at https://github.com/K00LDUD3/Unified-Learned-Dynamics-AD-FTC.

The core idea studied across this work is to lift physical sensor measurements into a structured auxiliary coordinate space, referred to throughout this report as a parallel space. The lifting relies on Koopman operator theory [1, 2, 20], which represents nonlinear flows linearly on a space of observable functions, combined with spectral eigenfunctions and isostable coordinates [3, 4, 5]. When full state measurements are unavailable (for instance, when velocity sensors are absent), delay-coordinate reconstruction based on Takens' embedding theorem [6, 7, 8] is used to map past measurements into the same parallel space. Control redistribution draws on constrained control allocation and the Attainable Moment Set [10, 11], alongside standard fault-tolerant control and disturbance-observer principles [12, 13], while stability analysis uses contraction theory [9], Lyapunov exponents [14], and basin stability [15].

### 1.1 General Physical System Description

The physical systems examined in this report are modeled as continuous-time nonlinear ordinary differential equations on a state space $\mathcal{X} \subseteq \mathbb{R}^n$ with $m$ bounded actuators:

$$
\dot{x}(t) = f(x(t)) + B(x(t))\, D(\alpha(t))\, u_{\mathrm{cmd}}(t) + \Delta f_{\mathrm{nl}}\bigl(x(t),\, D(\alpha(t)) u_{\mathrm{cmd}}(t)\bigr) + w_{\mathrm{ext}}(t), \tag{1}
$$

where $u_{\mathrm{cmd}}(t) \in [-u_{\max}, u_{\max}]^m$ is the commanded input vector, $D(\alpha) = \mathrm{diag}(\alpha_1, \dots, \alpha_m)$ with $\alpha_i \in (0, 1]$ represents multiplicative loss of effectiveness on each actuator channel, $\Delta f_{\mathrm{nl}}$ collects non-affine actuator distortion when present (such as quadratic electromagnetic forces or cubic valve warping), and $w_{\mathrm{ext}}(t)$ is an unknown additive external disturbance. An existing nominal controller $u_{\mathrm{base}}(t) = \pi_{\mathrm{base}}(x(t), x^*(t))$ remains permanently in the loop and computes the baseline command required to track a reference state $x^*(t)$.

The online fault handler receives only noisy measurements $y(t)$, the reference state $x^*(t)$, and the baseline command $u_{\mathrm{base}}(t)$. Its task is to output a modified command $u_{\mathrm{cmd}}(t)$ via a single continuous-time system of differential equations without discrete switching logic, while staying invisible during healthy operation and external load shocks.

Table 1: Glossary of primary physical and parallel-space symbols used throughout the report.

| Symbol | Dimension | Meaning |
| --- | --- | --- |
| $x(t)$, $y(t)$ | $\mathbb{R}^n$, $\mathbb{R}^{d_y}$ | True physical state and noisy sensor reading |
| $x^*(t)$ | $\mathbb{R}^n$ | Reference trajectory tracked by nominal controller |
| $u_{\mathrm{base}}(t)$, $u_{\mathrm{cmd}}(t)$ | $\mathbb{R}^m$ | Baseline command and compensated command applied to actuators |
| $u_{\max}$ | $\mathbb{R}_{>0}$ | Symmetric saturation limit on every actuator channel |
| $B(x)$, $d$ | $\mathbb{R}^{n \times m}$, $\mathbb{N}$ | Input effectiveness matrix and rank of actuated subspace |
| $\alpha(t)$, $\hat{\alpha}(t)$ | $(0, 1]^m$ | True actuator effectiveness vector and online estimate |
| $D(\alpha)$ | $\mathbb{R}^{m \times m}$ | Diagonal matrix $\mathrm{diag}(\alpha_1, \dots, \alpha_m)$ |
| $w_{\mathrm{ext}}(t)$ | $\mathbb{R}^n$ | Unknown additive external disturbance (e.g., step load) |
| $z(t) \in \mathcal{P}$ | $\mathbb{R}^{n_{\mathrm{obs}} + k_e}$ | Parallel-space state stacking normalized readings and lifted modes |
| $\Lambda_\theta$ | $\mathbb{R}^{k_e \times k_e}$ | Block-diagonal Real-Jordan Koopman spectral generator |

---

## 2. Quantitative Evaluation Metrics and Formulas

Measuring only a single tracking error number can hide serious defects in a feedback controller. For example, a high-gain controller can produce very small state error while rapidly switching actuator commands back and forth, wearing out hardware and consuming large amounts of power. Similarly, a detector can look fast during a fault test only because its alarm threshold is so sensitive that it fires falsely during ordinary external loads. For these reasons, every experiment in this report was scored on ten explicit quantitative metrics, defined below together with the reason each quantity was measured.

### 2.1 Post-Fault Tracking Error (RMS)

To measure how closely the closed-loop system follows the reference trajectory $x^*(t)$ after a fault ramp finishes settling at time $t_{\mathrm{post}}$, the Root Mean Square (RMS) error is computed over the post-fault window $[t_{\mathrm{post}}, T_{\mathrm{end}}]$:

$$
\mathrm{RMS} = \sqrt{\frac{1}{N_{\mathrm{post}}} \sum_{t_k \ge t_{\mathrm{post}}} \|x_{\mathrm{track}}(t_k) - x_{\mathrm{track}}^*(t_k)\|_2^2}, \tag{2}
$$

where $x_{\mathrm{track}}$ denotes the physical coordinates being regulated (position coordinates for mechanical systems, attitude parameters for the spacecraft, or full 2D state for the Hopf oscillator), and $N_{\mathrm{post}}$ is the number of discrete time steps in the window. True uncorrupted states are used inside Eq. (2) so measurement noise does not obscure real tracking performance.

### 2.2 Control Energy

Tracking error alone can be reduced artificially by spending excessive actuator power. To account for power expenditure, the squared $L_2$ control energy $E_u$ after fault onset $t_f$ is measured:

$$
E_u = \sum_{t_k \ge t_f} \|u_{\mathrm{cmd}}(t_k)\|_2^2 \, \Delta t. \tag{3}
$$

Comparing $E_u$ alongside RMS checks whether accuracy improvements come from better directional redistribution or merely from brute-force power expenditure.

### 2.3 Control Input Total Variation (TV)

Methods such as sliding-mode control suppress error by switching the command rapidly across a boundary layer. Even when average energy looks reasonable, high-frequency command chatter causes mechanical wear and excites unmodeled structural resonances. Command smoothness is quantified by the Total Variation (TV) of the applied control signal:

$$
\mathrm{TV}(u) = \sum_{t_k \ge t_f} \|u_{\mathrm{cmd}}(t_{k+1}) - u_{\mathrm{cmd}}(t_k)\|_2. \tag{4}
$$

Lower values indicate smoother actuator commands.

### 2.4 Detection Latency, Isolation Rate, and False Alarm Rate

To verify whether a controller genuinely identifies degraded hardware rather than reacting blindly to general disturbances, a persistent diagnostic flag is tracked. An alarm is declared at time $t_{\mathrm{det}}$ when any estimated channel effectiveness $\hat{\alpha}_i(t)$ remains strictly below a threshold $\alpha_{\mathrm{thr}}$ (set to 0.82 across the learned controllers) for $N_{\mathrm{persist}}$ consecutive steps. Three metrics follow directly:

1. Detection latency: $t_{\mathrm{lat}} = t_{\mathrm{det}} - t_f$ (in seconds) for a fault starting at $t_f$. This measures how early the controller warns of degradation during a slow ramp.
2. Fault isolation rate: the percentage of Monte Carlo trials in which the first channel flagged below threshold matches the truly degraded channel (or matches the truly degraded pair for two-actuator faults).
3. False alarm rate (FA): the percentage of healthy runs or external step-disturbance runs in which an alarm triggers at any point, or fault runs in which an alarm triggers before $t_f$. Measuring FA under both healthy operation and step external loads checks whether multiplicative actuator loss is separated cleanly from additive external shocks.

### 2.5 Effectiveness Estimation Error (MAE)

Beyond triggering a binary flag, accurate command redistribution requires reliable numerical estimates of $\alpha_i(t)$. Accuracy is measured by the post-fault Mean Absolute Error (MAE):

$$
\mathrm{MAE}_\alpha = \frac{1}{m N_{\mathrm{post}}} \sum_{t_k \ge t_{\mathrm{post}}} \sum_{i=1}^{m} |\hat{\alpha}_i(t_k) - \alpha_i(t_k)|. \tag{5}
$$

### 2.6 Attainable Moment Set Authority Margin

For any effectiveness matrix $B(x)$ and channel health vector $\alpha$, the set of all generalized forces achievable within actuator bounds $\|u\|_\infty \le u_{\max}$ forms a convex zonotope called the Attainable Moment Set (AMS) [10]:

$$
\mathcal{A}(x, \alpha) = \bigl\{\, B(x) D(\alpha) u \;\big|\; \|u\|_\infty \le u_{\max} \,\bigr\} \subset \mathrm{range}(B(x)). \tag{6}
$$

The directional support function of this zonotope along any unit vector $\hat{v}$ is $h_{\mathcal{A}}(\hat{v}; x, \alpha) = u_{\max} \sum_{i=1}^{m} \alpha_i |\hat{v}^T b_i(x)|$, where $b_i(x)$ is the $i$-th column of $B(x)$. The authority margin $\mu$ of a demanded force $v$ is defined as

$$
\mu(v; x, \alpha) = \frac{\|v\|_2}{h_{\mathcal{A}}(v / \|v\|_2; x, \alpha)}. \tag{7}
$$

When $\mu \le 1$, the demanded force lies inside the physically reachable zonotope and exact compensation is possible in principle. When $\mu > 1$, no actuator combination can produce $v$ without hitting saturation. Measuring $\mu$ links observed controller degradation directly to a hard geometric limit.

### 2.7 Maximal Lyapunov Exponent

On periodically driven nonlinear oscillators such as the double-well Duffing system, actuator weakening can push a regular periodic orbit through period-doubling bifurcations into chaos. RMS error alone does not distinguish a shifted periodic orbit from a chaotic strange attractor. To quantify chaos directly, the Maximal Lyapunov Exponent $\lambda_1$ is calculated using the Benettin tangent-renormalization method [14]. A nearby shadow trajectory starting at distance $\|\delta x(0)\| = \epsilon_0 = 10^{-6}$ is integrated alongside the nominal trajectory and rescaled every $T_r = 10\Delta t$ seconds:

$$
\lambda_1 = \frac{1}{K T_r} \sum_{k=1}^{K} \ln \frac{\|\delta x(k T_r)\|}{\epsilon_0}. \tag{8}
$$

A strictly negative value ($\lambda_1 < 0$) confirms an attracting periodic orbit, whereas $\lambda_1 > 0$ indicates exponential divergence of nearby trajectories (chaos).

### 2.8 Menck Basin Stability and Crash Rate

For systems with unstable equilibria and hard physical boundaries (such as a magnetic bearing rotor hitting its backup wall at radius $r_{\mathrm{crash}} = 0.65$), local stability near the reference orbit does not measure resilience against large perturbations. Following Menck et al. [15], Basin Stability $S_B$ is defined as the fraction of initial conditions sampled over a clearance disk $\mathcal{D} = \{q(0) : \|q(0)\|_2 \le r_{\mathrm{sample}}\}$ that remain bounded without crashing over a fixed horizon:

$$
S_B = \frac{1}{|\mathcal{G}|} \sum_{q_0 \in \mathcal{G}} \mathbb{I}\bigl[\max_{t \in [0, T]} \|q(t; q_0)\|_2 < r_{\mathrm{crash}}\bigr], \tag{9}
$$

where $\mathcal{G}$ is a uniform $23 \times 23$ grid restricted to $\mathcal{D}$ (461 initial points in the clearance disk). In time-domain Monte Carlo tests, the crash rate is the fraction of random-noise seeds reaching $\|q(t)\|_2 \ge r_{\mathrm{crash}}$.

### 2.9 Computational Footprint Sanity Check

As a brief sanity check to confirm that combining nonlinear-dynamics representations with neural embeddings remains computationally lightweight, every trained model is exported from PyTorch into flat NumPy arrays after offline training. Total parameter memory (in kilobytes for 32-bit floats) and average per-step CPU evaluation time (in microseconds) are logged purely to verify that the learned formulation does not introduce heavy computational overhead compared to classical state estimators.

---

## 3. Roadmap and Evolution Across Versions

The final architecture reported in Section 6 was not designed in a single step. It emerged through five stages of testing, failure analysis, and revision. Summarizing this progression explains why each component exists and clarifies the relationship between the two main pipelines examined in the repository.

### 3.1 Stage 1: Overactuation Analysis and Dense Koopman Lifting (SCAKD)

Initial experiments tested whether actuator health could be recovered passively while keeping the nominal controller running. On a simple one-dimensional system with two collinear actuators ($d = 1, m = 2$), passive estimation failed because the two channels produced identical effects on the state derivative. Moving to three symmetrically spaced actuators in a two-dimensional plane ($d = 2, m = 3$) broke this symmetry and allowed passive identification without injecting artificial probing noise (explained formally in Statement 1).

The first complete pipeline, named Synchronized Control-Affine Koopman Dynamics (SCAKD), lifted the normalized state $\tilde{x}$ through a neural encoder $\psi_\theta(\tilde{x})$ into $z = [\tilde{x};\, \psi_\theta(\tilde{x})]$ with an unstructured dense linear generator $K_\theta$. Online, a single continuous-time observer coupled to a Fisher-information parameter filter estimated actuator effectiveness $\hat{\alpha}(t)$ and external disturbances $\hat{w}(t)$ simultaneously, feeding an exact Redistributed Pseudo-Inverse (RPI) allocator. On the 2D Hopf oscillator and the 4D Active Magnetic Bearing, this dense pipeline achieved 0% false alarms, 100% isolation, and prevented rotor crashes.

However, stress tests conducted later on harder systems exposed three clear weaknesses of unstructured dense Koopman lifting:

1. On the 6D rigid-body spacecraft with four reaction wheels ($d = 3, m = 4$), dense unconstrained coupling in $K_\theta$ failed to separate internal drift from control acceleration cleanly, leaving a 51.6% error in the learned input matrix and causing 100% false alarms.
2. On the 4D hover craft with strongly rotating thrust vectors, dense lifting stayed stable (0% crash) but produced 100% false alarms and 0% fault isolation.
3. On the 4D oscillator with cubic and quadratic input distortion, the strictly affine assumption broke down, yielding 0% isolation and 0.0852 RMS error.

### 3.2 Stage 2: Structured Spectral Parallel Space (PS-NLD Version 1)

To give the lifted coordinates direct dynamical meaning and eliminate unstructured cross-talk, a second pipeline was built around a Structured Spectral Parallel Space (abbreviated PS-NLD). Rather than fitting a dense matrix $K_\theta$, the lifted eigenfunction coordinates $\phi_\theta(\tilde{x})$ were constrained to evolve under a block-diagonal Real-Jordan matrix $\Lambda_\theta$ containing complex oscillatory pairs and strictly contracting real modes.

An immediate training failure occurred during the first version of this model: minimizing the standard Koopman partial differential equation residual $\mathbb{E}[\|J_\phi \hat{f} - \Lambda \phi\|_2^2]$ caused the network outputs $\phi_\theta(\tilde{x})$ to collapse near zero (magnitude $\sim 10^{-2}$), achieving tiny loss (0.00001) while learning meaningless eigenfunctions. Replacing the naive residual with a variance-normalized Rayleigh residual combined with linear state reconstruction (Statement 3) resolved the collapse and recovered the exact analytical Hopf frequency and Floquet contraction rates from noisy healthy data alone.

Version 1 of the spectral controller was then tested on the 2D Hopf oscillator, the 6D driven double-well Duffing oscillator (where it eliminated all 13 chaotic regimes observed under blind control), and the 4D Active Magnetic Bearing (reducing crash rate from 100% to 0%).

### 3.3 Stage 3: Smooth Defect Pullback and Denoised Contraction (PS-NLD Version 2)

Comparing Version 1 against classical benchmarks on the 4D Active Magnetic Bearing revealed one main accuracy limitation alongside a practical implementation cleanup. Because magnetic bearing coil force grows quadratically with current and inversely with the squared air gap, a purely affine control allocation still left 0.0191 RMS tracking error during severe degradation ($\alpha_1 = 0.20$), whereas a chattering Disturbance Observer with Sliding Mode Control (DOB-SMC) reached 0.0123 RMS. In addition, evaluating full dense Jacobian matrices in Python was unnecessarily slow when closed-form directional derivatives were sufficient.

Version 2 resolved these issues without retraining any neural checkpoints or adding model parameters. Three mathematical refinements were added to the online ordinary differential equation:

1. Smooth residual defect pullback: the low-pass filtered observer discrepancy was fed back with gain $\kappa_d \in [0, 1)$ to cancel non-affine actuator errors and estimation lag smoothly without sliding-mode switching (Statement 7).
2. Actuated-subspace allocation and equation-free denoised contraction: control redistribution was projected strictly onto the data-discovered actuated subspace, paired with a learned coupling coordinate evaluated on the observer-filtered state $\hat{z}$ rather than noisy sensor readings.
3. Direct Jacobian-vector product evaluation and closed-form $2 \times 3$ allocation: simplifying the numerical update so per-step evaluation stayed well under a millisecond on a standard CPU.

On the 4D magnetic bearing at $\alpha_1 = 0.20$, Version 2 lowered post-fault RMS error from 0.0191 down to 0.00359 while expanding cold-start Basin Stability from 41.9% to 76.8%.

### 3.4 Stage 4: Multi-System Stress Testing, Collinearity, and Persistence Calibration

Expanding the benchmark suite to Systems 4, 5, 6, and 7 exposed two practical engineering failure modes that were subsequently fixed and verified:

- Closed-loop training collinearity (System 4 spacecraft): When offline training data came only from high-gain closed-loop maneuvers ($k_p = 36$), the control torque $u \approx -Kx$ was nearly collinear with the state drift, causing the learned input matrix error to sit between 65% and 87%. Adding six unforced coasting runs ($u = 0$) alongside excited multi-sine maneuvers broke the collinearity and reduced the spectral model's input matrix error to 1.81%, whereas dense Koopman lifting on the exact same dataset remained stuck at 51.63%.
- Sharp step-load onset false alarms (Systems 4 and 6): When a sudden external torque shock hit a plant with moderate natural excitation, the high-pass filter transient decayed as $e^{-\omega_{\mathrm{dc}}(t - t_{\mathrm{step}})}$. Because the initial alarm persistence window was shorter than this decay time, a brief dip triggered 100% step-load false alarms on the spacecraft and non-affine oscillator in Iterations 8 and 9. Matching the persistence duration to the high-pass time constant ($T_{\mathrm{persist}} \ge 1.8 / \omega_{\mathrm{dc}}$) and disabling always-on defect pullback on low-excitation plants removed all step-load false alarms (0% across all systems in Iteration 11) without losing fault isolation.

### 3.5 Stage 5: Partial-State Sensing Without Velocity Sensors (Class B v1 to v2)

To test whether the spectral parallel space could operate when velocity probes are absent, a delay-coordinate version (Class B) was trained using only noisy rotor positions on the 4D Active Magnetic Bearing. Version 1 used a constant input matrix $B_0$ in delay space; it reduced crashes at $\alpha_1 = 0.25$ from 100% down to 20% with 0% false alarms, but failed completely at identifying which coil degraded (0% isolation) because the air-gap sensitivity varies strongly with rotor position.

Two further failures were encountered while upgrading Class B to Version 2:

- Taking finite differences of delayed positions, $(q(t) - q(t-\tau))/\tau$, to form pseudo-velocity inputs amplified the 0.004 sensor noise by a factor of 141, raising physics prediction MSE to 0.799 and making training diverge. Lifting the raw un-differentiated delay window directly with a regularized state-dependent network $B_{\mathrm{net}}(s_W)$ dropped prediction MSE to 0.00132 and unlocked 100% per-coil isolation.
- Enabling high-gain defect pullback inside position-only delay space caused instability once compensation turned on, because the combination of relative degree two and the delay window ($\tau = 0.015$ s) introduced more than 90 degrees of phase lag. Keeping pure state-dependent exact redistribution in Class B v2 resolved this instability and reached 0% crashes (5/5 trials) at $\alpha_1 = 0.25$ with 100% coil isolation.

![Comparison of the two main continuous-time pipelines studied in this project](figures/fig00_pipeline_comparison.png)

Figure 1: Comparison of the two main continuous-time pipelines studied in this project. Both train offline on healthy telemetry only and retain the nominal controller $u_{\mathrm{base}}$ online without discrete switching.

---

## 4. Mathematical Formulation and Analytical Bridges

This section lays out the equations behind the spectral parallel-space architecture. Rather than asserting results without context, each analytical property is presented as a numbered statement with its derivation directly below, serving as a quantitative bridge to the test setups and numerical results in Sections 5 and 6. A glossary of derivation variables is provided in Table 2.

Table 2: Glossary of symbols appearing in Statements 1 through 7 and their proofs.

| Symbol | Domain | Definition in Derivations |
| --- | --- | --- |
| $P_i$ | $\mathbb{R}^{d \times d}$ | Rank-1 actuator projection dyad $b_i b_i^T (B B^T)^{-1}$ |
| $M(\alpha)$ | $\mathbb{R}^{d \times d}$ | Effective delivered force map $B D(\alpha) B^+ = \sum_{i=1}^m \alpha_i P_i$ |
| $\Phi_\theta$, $\phi_\theta$ | $\mathbb{R}^{n_{\mathrm{obs}}+k_e}$, $\mathbb{R}^{k_e}$ | Full parallel-space map and learned eigenfunction block |
| $\sigma_j, \omega_j, \lambda_r$ | $\mathbb{R}$ | Complex decay rates, frequencies, and real contracting rates in $\Lambda_\theta$ |
| $J_{\Phi_\theta}$, $\mathcal{G}_\theta$ | $\mathbb{R}^{(n+k_e)\times n}$, $\mathbb{R}^{(n+k_e)\times m}$ | Lifting Jacobian and tangent-bundle input pushforward $J_{\Phi_\theta} B_\theta$ |
| $V_{\mathrm{spec}}$ | $\mathbb{R}_{\ge 0}$ | Spectral isostable Lyapunov energy built from contracting modes |
| $\hat{z}, \hat{d}, \hat{d}_{\mathrm{ctrl}}$ | $\mathbb{R}^{n+k_e}, \mathbb{R}^n, \mathbb{R}^{n_a}$ | Observer parallel state, defect integral, and smoothed control defect |
| $L, \omega_d, \omega_{\mathrm{dc}}$ | $\mathbb{R}_{>0}$ | Observer coupling gain, defect filter bandwidth, and high-pass cutoff |
| $M_{\mathrm{sig}}, r_{\mathrm{sig}}$ | $\mathbb{R}^{m\times m}, \mathbb{R}^m$ | Exponentially forgotten Fisher information matrix and cross-term |
| $\beta_f, \lambda_a, \tau_a$ | $\mathbb{R}_{>0}$ | Forgetting rate, proximal damping, and estimation time constant |
| $\kappa_d, \rho$ | $[0,1), \mathbb{R}_{>0}$ | Smooth defect pullback gain and channel gain ratio $\alpha_{\mathrm{true}} / \hat{\alpha}$ |
| $G_{\mathrm{couple}}, s_{\mathrm{sync}}$ | $\mathbb{R}^{n_u \times n_a}, \mathbb{R}^{n_a}$ | Learned drift coupling block ($n_u = n - n_a$) and denoised contraction coordinate |

### 4.1 Why Overactuation Matters and Where Identifiability Stops

A central question in fault-tolerant control is under what exact structural conditions individual channel degradation $\alpha_1, \dots, \alpha_m$ can be isolated passively during normal operation without injecting artificial test signals. The following statement establishes a sharp algebraic rank condition that determines which actuator geometries are chosen in Section 5.

Statement 1 (Passive Identifiability and the Dyad-Rank Bound). Let $B = [b_1, \dots, b_m] \in \mathbb{R}^{d \times m}$ have full row rank $d$, and let the nominal controller apply linear minimum-norm allocation $u_{\mathrm{base}}(t) = B^+ v_{\mathrm{base}}(t)$, where $B^+ = B^T (B B^T)^{-1}$ and $v_{\mathrm{base}}(t) \in \mathbb{R}^d$ stays unsaturated. Define the rank-1 projection matrices $P_i := b_i b_i^T (B B^T)^{-1} \in \mathbb{R}^{d \times d}$ for $i = 1, \dots, m$. Along any trajectory where $\mathrm{span}\{v_{\mathrm{base}}(t)\}_{t \in [t_0, t_1]} = \mathbb{R}^d$, the vector $\alpha$ is uniquely recoverable from the delivered force $v_{\mathrm{act}}(t) = B D(\alpha) u_{\mathrm{base}}(t)$ without null-space probing if and only if $\{P_1, \dots, P_m\}$ are linearly independent, i.e.,

$$
\mathrm{rank}\bigl[\mathrm{vec}(P_1), \dots, \mathrm{vec}(P_m)\bigr] = m. \tag{10}
$$

Because the space of symmetric $d \times d$ matrices has dimension $d(d+1)/2$, a necessary condition for passive identifiability of bipolar linear actuators is

$$
m \le \frac{d(d+1)}{2}. \tag{11}
$$

Proof. Substituting $u_{\mathrm{base}}(t) = B^T (B B^T)^{-1} v_{\mathrm{base}}(t)$ into $v_{\mathrm{act}}(t) = B D(\alpha) u_{\mathrm{base}}(t)$ yields

$$
v_{\mathrm{act}}(t) = \left(\sum_{i=1}^{m} \alpha_i b_i b_i^T (B B^T)^{-1}\right) v_{\mathrm{base}}(t) = \left(\sum_{i=1}^{m} \alpha_i P_i\right) v_{\mathrm{base}}(t) =: M(\alpha)\, v_{\mathrm{base}}(t).
$$

Since $v_{\mathrm{base}}(t)$ spans $\mathbb{R}^d$ over $[t_0, t_1]$, knowing both $v_{\mathrm{base}}(t)$ and $v_{\mathrm{act}}(t)$ fixes the matrix $M(\alpha)$ uniquely. Thus $\alpha \mapsto M(\alpha)$ is injective if and only if $\sum_{i=1}^m c_i P_i = 0$ implies $c = 0$, which is Eq. (10). Multiplying on the right by the invertible positive definite matrix $B B^T$ maps each $P_i$ to $b_i b_i^T \in \mathrm{Sym}(d)$. Since $\dim \mathrm{Sym}(d) = d(d+1)/2$, at most $d(d+1)/2$ matrices can be linearly independent, yielding Eq. (11).

This statement provides three direct quantitative design consequences:

1. A square system ($m = d$) satisfies Eq. (11) and allows fault isolation, but has no null space to redistribute load once an actuator weakens past saturation (tested in Probe 7a).
2. Planar systems with $d = 2$ and three symmetric actuators at $0^\circ, 120^\circ, 240^\circ$ satisfy $m = 3 = d(d+1)/2$ with full dyad rank 3 (condition number $\sqrt{2} \approx 1.414$). Similarly, a 3D rigid body ($d = 3$) with a four-wheel pyramid satisfies $m = 4 \le 6$ with full dyad rank 4.
3. Adding a fourth bipolar actuator in a 2D plane ($d = 2, m = 4 > 3$) strictly violates Eq. (11), creating a 1D unidentifiable null space (verified directly in Probe 7b).

### 4.2 Parallel-Space Structure and Class A vs. Class B Mappings

To represent nonlinear dynamics in a linear spectral form, measurements are lifted into a parallel space $\mathcal{P} = \mathbb{R}^{n_{\mathrm{obs}}} \oplus \mathbb{R}^{k_e}$ carrying a block-diagonal Real-Jordan generator $\Lambda_\theta \in \mathbb{R}^{k_e \times k_e}$:

$$
\Lambda_\theta = \mathrm{blkdiag}\!\left(
\begin{bmatrix} \sigma_1 & -\omega_1 \\ \omega_1 & \sigma_1 \end{bmatrix}, \dots,
\begin{bmatrix} \sigma_p & -\omega_p \\ \omega_p & \sigma_p \end{bmatrix},
\lambda_1, \dots, \lambda_q
\right), \qquad k_e = 2p + q, \quad \lambda_r < 0. \tag{12}
$$

Each $2 \times 2$ block encodes a complex-conjugate Koopman eigenpair $\sigma_j \pm i\omega_j$ (oscillation frequency $\omega_j$ and decay rate $\sigma_j$), while each real scalar $\lambda_r < 0$ encodes a contracting isostable mode. Two measurement classes map into the same space $\mathcal{P}$:

- Class A (full-state lifting): Given full state $x \in \mathbb{R}^n$, normalized as $\tilde{x} = \Sigma_x^{-1}(x - \mu_x)$, the map is $z = \Phi_\theta(x) = [\tilde{x};\, \phi_\theta(\tilde{x})]$ with block upper-triangular generator

$$
K_\theta = \begin{bmatrix} C_x & C_\phi \\ 0 & \Lambda_\theta \end{bmatrix} \in \mathbb{R}^{(n+k_e) \times (n+k_e)}. \tag{13}
$$

- Class B (partial-state delay embedding): Given partial readings $y(t) = h(x(t)) \in \mathbb{R}^{d_y}$ with $d_y < n$, a causal delay vector $s_W(t) = [y(t), y(t-\tau), \dots, y(t-(W-1)\tau)]^T \in \mathbb{R}^{W d_y}$ is constructed with $W d_y > 2 d_M$ (where $d_M$ is the attractor box-counting dimension) and lifted via $z = \Phi_\theta(s_W) = [\tilde{s}_W;\, \phi_\theta(\tilde{s}_W)]$ under the identical structure Eq. (13).

![Parallel-space classification: Class A full-state vs. Class B position-only delay embedding](figures/fig00_parallel_classes.png)

Figure 2: Parallel-space classification: both full-state measurements (Class A) and partial position-only delay windows (Class B) map into the same spectral parallel space and online control structure.

Statement 2 (Invariant Spectral Subspace and Coordinate-Invariant Control Pullback). Under Eqs. (12)–(13) with control pushforward parameterized via the chain rule $\mathcal{G}_\theta := J_{\Phi_\theta} B_\theta$:

1. The lifted coordinates $\phi = (\phi_1, \dots, \phi_{k_e})^T$ span a Koopman-invariant subspace of the autonomous parallel-space flow $\dot{z} = K_\theta z$, with complex pairs $\Phi_j = \phi_{2j-1} + i\phi_{2j}$ satisfying $\dot{\Phi}_j = (\sigma_j + i\omega_j)\Phi_j$ and real modes satisfying $\dot{\phi}_r = \lambda_r \phi_r$.
2. In Class B, for generic $(f, h, \tau)$ with $W d_y > 2 d_M$, Takens' embedding theorem [6] implies that the delay map $\Psi_{\mathrm{Takens}}$ is a $C^1$-diffeomorphism on the attractor; hence every eigenfunction pulls back to delay coordinates with the identical spectrum $\Lambda_\theta$.
3. Because the upper block of $J_{\Phi_\theta} = [I;\, J_{\phi_\theta}]$ is the identity matrix, $\ker(J_{\Phi_\theta}) = \{0\}$ everywhere. Consequently, matching lifted control vector fields is algebraically equivalent to matching physical control inputs:

$$
\mathcal{G}_\theta D(\hat{\alpha}) u_{\mathrm{cmd}} = \mathcal{G}_\theta u_{\mathrm{base}} \iff B_\theta D(\hat{\alpha}) u_{\mathrm{cmd}} = B_\theta u_{\mathrm{base}}, \tag{14}
$$

making $u_{\mathrm{cmd}}$ and the authority margin $\hat{\mu}$ invariant to arbitrary neural reparameterizations of $\phi_\theta$.

Proof. (1) Because the lower-left block of $K_\theta$ in Eq. (13) is zero, $\dot{\phi} = \Lambda_\theta \phi$. Expanding each $2\times 2$ block gives $\dot{\Phi}_j = (\sigma_j \phi_{2j-1} - \omega_j \phi_{2j}) + i(\omega_j \phi_{2j-1} + \sigma_j \phi_{2j}) = (\sigma_j + i\omega_j)\Phi_j$. (2) Let $\mathcal{F}^t$ be the physical flow and $\tilde{\mathcal{F}}^t = \Psi_{\mathrm{Takens}} \circ \mathcal{F}^t \circ \Psi_{\mathrm{Takens}}^{-1}$ the conjugate delay flow; defining $\tilde{\Phi}_j = \Phi_j \circ \Psi_{\mathrm{Takens}}^{-1}$ gives $\tilde{\Phi}_j(\tilde{\mathcal{F}}^t(s_W)) = \Phi_j(\mathcal{F}^t(x)) = e^{(\sigma_j + i\omega_j)t}\tilde{\Phi}_j(s_W)$. (3) Setting $\Delta v = B_\theta D(\hat{\alpha}) u_{\mathrm{cmd}} - B_\theta u_{\mathrm{base}}$, it follows that $J_{\Phi_\theta}\Delta v = [\Delta v;\, J_{\phi_\theta}\Delta v] = 0$ if and only if $\Delta v = 0$.

### 4.3 Preventing Mode Collapse During Offline Training

Training a neural eigenfunction network $\phi_\theta(\tilde{x})$ directly on finite-difference healthy state derivatives $\dot{\tilde{x}}$ requires a loss function that enforces $\dot{\phi} = \Lambda_\theta \phi$ along the unforced drift $\hat{f}(\tilde{x}) = C_x \tilde{x} + C_\phi \phi_\theta(\tilde{x})$ while preventing degenerate zero outputs.

Statement 3 (Scale-Invariant Rayleigh Koopman Loss). Consider the unnormalized residual $\mathcal{L}_{\mathrm{PDE}}^{\mathrm{naive}}(\phi, \Lambda) = \mathbb{E}[\|J_\phi \hat{f} - \Lambda \phi\|_2^2]$. Because $\mathcal{L}_{\mathrm{PDE}}^{\mathrm{naive}}(c\phi, \Lambda) = c^2 \mathcal{L}_{\mathrm{PDE}}^{\mathrm{naive}}(\phi, \Lambda)$ for all $c \in \mathbb{R}$, this objective admits a trivial global minimum at $\phi \equiv 0$ for every $\Lambda$. Pairing the variance-normalized Rayleigh residual with linear state reconstruction,

$$
\mathcal{L}_{\mathrm{PDE}}^{\mathrm{norm}} = \frac{1}{k_e} \sum_{j=1}^{k_e} \frac{\mathbb{E}\bigl[(J_{\phi_j}\hat{f} - (\Lambda_\theta \phi)_j)^2\bigr]}{\mathrm{Var}(\phi_j) + \epsilon}, \qquad \mathcal{L}_{\mathrm{rec}} = \mathbb{E}\bigl[\|\tilde{x} - C_{\mathrm{dec}} \phi(\tilde{x})\|_2^2\bigr], \tag{15}
$$

yields scale invariance as $\epsilon \to 0$ and strictly excludes $\phi \equiv 0$ since $\mathcal{L}_{\mathrm{rec}}(0) = \mathrm{Var}(\tilde{x}) = n > 0$.

Proof. Replacing $\phi$ by $c\phi$ ($c \neq 0$) scales both the numerator $(J_{c\phi_j}\hat{f} - (\Lambda_\theta c\phi)_j)^2$ and the denominator $\mathrm{Var}(c\phi_j)$ by $c^2$, leaving the ratio unchanged as $\epsilon \to 0$. At $\phi \equiv 0$, $C_{\mathrm{dec}}\phi = 0$, so $\mathcal{L}_{\mathrm{rec}}(0) = \mathbb{E}[\|\tilde{x}\|_2^2] = n$ because each normalized coordinate has unit variance.

In practice, the full offline objective combines one-step physical derivative prediction $\mathcal{L}_{\mathrm{phys}} = \mathbb{E}[\|\dot{\tilde{x}} - (C_x \tilde{x} + C_\phi \phi + B_\theta(\tilde{x}) u)\|_2^2]$ with $\mathcal{L}_{\mathrm{PDE}}^{\mathrm{norm}}$, $\mathcal{L}_{\mathrm{rec}}$, and mild L2 regularization on the state-dependent perturbation of $B_\theta(\tilde{x}) = B_0 + \Delta B_\theta(\tilde{x})$.

### 4.4 Spectral Isostable Lyapunov Energy

Following Mauroy and Mezic [3, 4], strictly contracting eigenfunctions ($\sigma_j = \mathrm{Re}(\lambda_j) < 0$) construct a global Lyapunov candidate directly in the learned parallel space.

Statement 4 (Exponential Decay and Degradation-Induced Contraction Erosion). Let $\mathcal{S}$ index all strictly contracting modes of $\Lambda_\theta$ with positive weights $c_j > 0$, and define along any nominal orbit $x^*(t)$:

$$
V_{\mathrm{spec}}(x, x^*) = \frac{1}{2} \sum_{j \in \mathcal{S}} c_j \bigl|\Phi_j(x) - \Phi_j(x^*)\bigr|^2. \tag{16}
$$

Then: (1) along the unforced flow $\dot{x} = f(x)$, $\dot{V}_{\mathrm{spec}} \le -2\sigma_{\min} V_{\mathrm{spec}}$ where $\sigma_{\min} = \min_{j \in \mathcal{S}} |\sigma_j| > 0$; (2) under blind nominal allocation $u_{\mathrm{base}} = B^+ v_{\mathrm{base}}$ with degraded actuators $D(\alpha)$, the closed-loop time derivative incurs the anisotropic perturbation

$$
\dot{V}_{\mathrm{cl}}(\alpha) = \dot{V}_{\mathrm{cl}}(\mathbf{1}) + \nabla_x V_{\mathrm{spec}}(x)^T \bigl(M(\alpha) - I_d\bigr) v_{\mathrm{base}}(x), \tag{17}
$$

where $M(\alpha) = B D(\alpha) B^+$; (3) adding a smooth projected Lyapunov gradient force $\Delta v_{\mathrm{CLF}} = -\kappa_V \eta(V_{\mathrm{spec}}) \Pi_{\mathrm{range}(B)} \nabla_x V_{\mathrm{spec}}$ with $\eta(V) \ge 0$ contributes $-\kappa_V \eta(V_{\mathrm{spec}}) \|\Pi_{\mathrm{range}(B)}\nabla_x V_{\mathrm{spec}}\|_2^2 \le 0$ to $\dot{V}_{\mathrm{cl}}$.

Proof. (1) Letting $\Delta\Phi_j = \Phi_j(x) - \Phi_j(x^*)$, linearity gives $\frac{d}{dt}\Delta\Phi_j = (\sigma_j + i\omega_j)\Delta\Phi_j$. Differentiating $V_{\mathrm{spec}} = \frac{1}{2}\sum_{j\in\mathcal{S}} c_j \Delta\Phi_j \overline{\Delta\Phi_j}$ cancels the imaginary parts $\pm i\omega_j$, leaving $\dot{V}_{\mathrm{spec}} = \sum_{j\in\mathcal{S}} \sigma_j c_j |\Delta\Phi_j|^2 \le -2\sigma_{\min} V_{\mathrm{spec}}$. (2) Applying the chain rule to $\dot{x} = f(x) + M(\alpha) v_{\mathrm{base}}$ and adding and subtracting $\nabla_x V_{\mathrm{spec}}^T v_{\mathrm{base}}$ gives Eq. (17). (3) Substituting $v_{\mathrm{act}} = v_{\mathrm{base}} + \Delta v_{\mathrm{CLF}}$ cancels $(M(\alpha) - I_d) v_{\mathrm{base}}$ and adds $\nabla_x V_{\mathrm{spec}}^T \Delta v_{\mathrm{CLF}} = -\kappa_V \eta(V_{\mathrm{spec}}) \|\Pi_{\mathrm{range}(B)}\nabla_x V_{\mathrm{spec}}\|_2^2 \le 0$.

### 4.5 Decoupled Observer and Zero-Bias Proximal Fisher Estimator

To estimate actuator effectiveness $\hat{\alpha}(t)$ online without numerically differentiating noisy sensor measurements and without confusing constant external loads for actuator loss, the observer runs inside the learned parallel space with coupling gain $L > \max_j \mathrm{Re}\lambda_j(K_\theta)$:

$$
\begin{aligned}
\dot{\hat{x}}_n &= C_x \hat{x}_n + C_\phi \hat{\phi} + B_\theta(\hat{x}_n)(\hat{\alpha} \odot u_{\mathrm{cmd}}) + \hat{d} + L(x_n - \hat{x}_n), \\
\dot{\hat{\phi}} &= \Lambda_\theta \hat{\phi} + J_{\phi_\theta}(\hat{x}_n)\bigl(B_\theta(\hat{x}_n)(\hat{\alpha} \odot u_{\mathrm{cmd}}) + \hat{d}\bigr) + L(\phi_\theta(x_n) - \hat{\phi}), \\
\dot{\hat{d}} &= \omega_d L (x_n - \hat{x}_n),
\end{aligned} \tag{18–20}
$$

where $\odot$ denotes element-wise multiplication. On the data-discovered actuated rows $\mathcal{I}_a$ (rows where $\|B_0[i,:]\|_2 > 0.25 \max_j \|B_0[j,:]\|_2$), matched low-pass filters track the regressor matrix $\Phi_u = B_a \mathrm{diag}(u_{\mathrm{cmd}})$ and predicted control input:

$$
\dot{\Phi}_f = \omega_d(\Phi_u - \Phi_f), \qquad \dot{q}_f = \omega_d\bigl(B_a(\hat{\alpha}\odot u_{\mathrm{cmd}}) - q_f\bigr), \qquad y_f = \hat{d}_a + q_f. \tag{21}
$$

Low-frequency DC baselines $(\Phi_{\mathrm{dc}}, y_{\mathrm{dc}})$ are tracked via first-order filters at cutoff $\omega_{\mathrm{dc}}$ and subtracted to form oscillatory components $\Phi_{\mathrm{ac}} = \Phi_f - \Phi_{\mathrm{dc}}$ and $y_{\mathrm{ac}} = y_f - y_{\mathrm{dc}}$. These drive the Zero-Bias Proximal Fisher ordinary differential equation:

$$
\begin{aligned}
\dot{M}_{\mathrm{sig}} &= -\beta_f M_{\mathrm{sig}} + w_{\mathrm{rob}}\, \Phi_{\mathrm{ac}}^T \Phi_{\mathrm{ac}}, \\
\dot{r}_{\mathrm{sig}} &= -\beta_f r_{\mathrm{sig}} + w_{\mathrm{rob}}\, \Phi_{\mathrm{ac}}^T y_{\mathrm{ac}}, \\
\dot{\hat{\alpha}}_{\mathrm{raw}} &= \tau_a^{-1} (M_{\mathrm{sig}} + \lambda_a I_m)^{-1} (r_{\mathrm{sig}} - M_{\mathrm{sig}} \hat{\alpha}_{\mathrm{raw}}),
\end{aligned} \tag{22–24}
$$

where $w_{\mathrm{rob}} = 1 / (1 + \|y_{\mathrm{ac}} - \Phi_{\mathrm{ac}}\hat{\alpha}\|_2^2 / \delta_c^2)$ is a smooth Cauchy weight that limits sensitivity to sudden external shock transients.

Statement 5 (Total-Defect Identity and Zero Shrinkage Bias). Under Eqs. (18)–(24) in the fast-observer limit ($L \gg \omega_d$) with piecewise-constant external disturbance $w_{\mathrm{ext}}$ and slowly varying $\alpha_{\mathrm{true}}$:

1. The DC-subtracted regression satisfies $y_{\mathrm{ac}}(t) = \Phi_{\mathrm{ac}}(t)\alpha_{\mathrm{true}} + O(e^{-\omega_{\mathrm{dc}}(t - t_{\mathrm{step}})})$, algebraically decoupling constant external loads from oscillatory actuator loss without allowing a separate disturbance state to absorb periodic fault torque.
2. For any proximal damping $\lambda_a > 0$, whenever $\Phi_{\mathrm{ac}}$ is persistently exciting ($M_{\mathrm{sig}}(t) \succeq c_0 I_m \succ 0$), the unique equilibrium of Eq. (24) is $\hat{\alpha}^* = \alpha_{\mathrm{true}}$ with zero ridge shrinkage bias, and parameter error $\tilde{\alpha} = \alpha_{\mathrm{true}} - \hat{\alpha}_{\mathrm{raw}}$ decays exponentially at rate at least $c_0 / (\tau_a (c_{\max} + \lambda_a))$.
3. Setting the diagnostic persistence window to $T_{\mathrm{persist}} = N_{\mathrm{persist}} \Delta t \ge 1.8 / \omega_{\mathrm{dc}}$ ensures that transient high-pass spikes from step external disturbances decay by more than $e^{-1.8} \approx 83\%$ before any alarm can latch.

Proof. (1) Subtracting Eq. (18) from the true plant gives $\dot{e}_x \approx d_{\mathrm{true}} - \hat{d} - L e_x$, where $d_{\mathrm{true}} = B_\theta((\alpha_{\mathrm{true}} - \hat{\alpha})\odot u_{\mathrm{cmd}}) + w_{\mathrm{ext}}$. For $L \gg \omega_d$, $L e_x \approx d_{\mathrm{true}} - \hat{d}$, so Eq. (20) becomes $\dot{\hat{d}} = \omega_d (d_{\mathrm{true}} - \hat{d})$. Denoting the first-order low-pass operator by $\mathcal{H}_{\omega_d}(s) = \omega_d / (s + \omega_d)$, linearity yields $y_f = \hat{d}_a + q_f = \mathcal{H}_{\omega_d}[B_a(\alpha_{\mathrm{true}}\odot u_{\mathrm{cmd}}) + w_{\mathrm{ext}}] = \Phi_f \alpha_{\mathrm{true}} + \mathcal{H}_{\omega_d}[w_{\mathrm{ext}}]$, cancelling $\hat{\alpha}$ identically. Applying the high-pass operator $I - \mathcal{H}_{\omega_{\mathrm{dc}}}$ attenuates any constant step in $w_{\mathrm{ext}}$ at rate $e^{-\omega_{\mathrm{dc}}(t - t_{\mathrm{step}})}$, leaving $y_{\mathrm{ac}} = \Phi_{\mathrm{ac}}\alpha_{\mathrm{true}}$. (2) Substituting $r_{\mathrm{sig}} = M_{\mathrm{sig}}\alpha_{\mathrm{true}}$ into Eq. (24) yields $r_{\mathrm{sig}} - M_{\mathrm{sig}}\hat{\alpha}_{\mathrm{raw}} = M_{\mathrm{sig}}\tilde{\alpha}$, so $\dot{\hat{\alpha}}_{\mathrm{raw}} = 0 \iff \hat{\alpha}^* = \alpha_{\mathrm{true}}$ regardless of $\lambda_a > 0$. Differentiating $W(\tilde{\alpha}) = \frac{1}{2}\|\tilde{\alpha}\|_2^2$ gives

$$
\dot{W} = -\frac{1}{\tau_a} \tilde{\alpha}^T (M_{\mathrm{sig}} + \lambda_a I_m)^{-1} M_{\mathrm{sig}} \tilde{\alpha} \le -\frac{2 c_0}{\tau_a (c_{\max} + \lambda_a)} W,
$$

since $M_{\mathrm{sig}}$ and $(M_{\mathrm{sig}} + \lambda_a I_m)^{-1}$ commute with positive eigenvalues $\mu_i / (\mu_i + \lambda_a) \ge c_0 / (c_{\max} + \lambda_a)$. (3) At $t - t_{\mathrm{step}} = 1.8/\omega_{\mathrm{dc}}$, the exponential step residual drops to $e^{-1.8} \approx 0.165$, preventing false latch while leaving persistent multiplicative faults intact.

### 4.6 Suppression of Degradation-Induced Period-Doubling Cascades

When an actuator weakens on a periodically forced oscillator such as the double-well Duffing system, blind allocation reduces restoring stiffness along the weakened axis, pushing a Floquet multiplier through $-1$ and initiating a period-doubling cascade into chaos [16, 19].

Statement 6 (Poincare Map Invariance Inside the Attainable Moment Set). Consider a $T$-periodically driven system whose healthy closed-loop flow under $u_{\mathrm{base}}$ possesses an attracting period-1 orbit $\Gamma^*$ with stroboscopic Poincare map $P_{\mathbf{1}}$ and maximal Lyapunov exponent $\lambda_1(\mathbf{1}) < 0$. If $\hat{\alpha} = \alpha$ and $\max_{t \in [0, T]} \mu(v_{\mathrm{base}}(t); \alpha) \le 1$, then exact Redistributed Pseudo-Inverse allocation (cascaded generalized inverse [11]) satisfies $B D(\alpha) u_{\mathrm{cmd}} \equiv B u_{\mathrm{base}}$ with $\|u_{\mathrm{cmd}}\|_\infty \le u_{\max}$ on an open neighborhood of $\Gamma^*$. Consequently, $P_\alpha^{\mathrm{RPI}} \equiv P_{\mathbf{1}}$ and $\lambda_1^{\mathrm{RPI}}(\alpha) \equiv \lambda_1(\mathbf{1}) < 0$, suppressing the period-doubling cascade throughout the interior of the Attainable Moment Set.

Proof. For $d = 2, m = 3$ and any $v \in \mathcal{A}(\alpha)$, let $u^{(0)} = (B D(\alpha))^+ v$. If $\|u^{(0)}\|_\infty \le u_{\max}$, feasibility holds immediately. Otherwise, the solution line $L_v = \{u^{(0)} + s\eta : s \in \mathbb{R}\}$ with $\eta \in \ker(B D(\alpha)) \setminus \{0\}$ intersects the cube $[-u_{\max}, u_{\max}]^3$ on a nonempty closed segment. Freezing the maximally violating coordinate at $\pm u_{\max}$ selects the cube facet intersected by $L_v$, and solving the remaining invertible $2\times 2$ subsystem recovers an exact feasible point $u^* \in L_v \cap [-u_{\max}, u_{\max}]^3$. Because the closed-loop vector field coincides identically with the healthy vector field on a tubular neighborhood of $\Gamma^*$, the time-$T$ stroboscopic map $P_\alpha^{\mathrm{RPI}}$ and its variational Jacobian coincide identically with those of the healthy plant.

### 4.7 Smooth Defect Pullback and Non-Affine Cancellation (Version 2)

When physical actuators are strongly non-affine (as in the quadratic coil force of the magnetic bearing or the cubic input distortion of System 6), exact affine redistribution $B_a D(\hat{\alpha}) u_{\mathrm{cmd}} = B_a u_{\mathrm{base}}$ still leaves an uncancelled force residual $\Delta f_{\mathrm{nl}}$. Version 2 augments the target generalized force on the actuated subspace $\mathbb{R}^{n_a}$ with a smooth low-pass filtered defect term $\hat{d}_{\mathrm{ctrl}}$ ($\dot{\hat{d}}_{\mathrm{ctrl}} = \omega_c (\hat{d}_a - \hat{d}_{\mathrm{ctrl}})$) and a denoised contraction term evaluated on the observer state $\hat{z}$:

$$
B_a(x) D(\hat{\alpha}) u_{\mathrm{cmd}} = B_a(x) u_{\mathrm{base}} - \kappa_d \hat{d}_{\mathrm{ctrl}} - \kappa_s \gamma(\hat{\mu})\, s_{\mathrm{sync}}(\hat{z}, z^*) - \kappa_V \gamma(\hat{\mu})\, \nabla_{x_a} V_{\mathrm{spec}}(\hat{z}, z^*), \tag{25}
$$

where $\kappa_d \in [0, 1)$ and $\gamma(\hat{\mu}) = \mathrm{clip}(1.15 - 0.85\hat{\mu}, 0.15, 1.0)$ tapers the auxiliary contraction force gently near saturation. The contraction coordinate $s_{\mathrm{sync}}$ is discovered directly from the learned drift Jacobian coupling between actuated rows $\mathcal{I}_a$ and unactuated rows $\mathcal{I}_u = \{1, \dots, n\} \setminus \mathcal{I}_a$:

$$
G_{\mathrm{couple}} := \bigl(C_x + C_\phi J_{\phi_\theta}(0)\bigr)[\mathcal{I}_u, \mathcal{I}_a], \qquad s_{\mathrm{sync}}(\hat{z}, z^*) := \Delta \hat{x}_n[\mathcal{I}_a] + \lambda_c\, \widehat{G}_{\mathrm{couple}}^T\, \Delta \hat{x}_n[\mathcal{I}_u], \tag{26}
$$

where $\widehat{G}_{\mathrm{couple}}$ column-normalizes the dominant kinematic entries of $G_{\mathrm{couple}}$. On the 4D magnetic bearing, Eq. (26) automatically identifies the position-velocity coupling

$$
G_{\mathrm{couple}} = \begin{bmatrix} 1.785 & 0.070 \\ -0.135 & 1.749 \end{bmatrix} \approx \frac{\sigma_v}{\sigma_q} I_2
$$

without hardcoded state indices, while on the 6D driven Duffing system it couples $(v_x, q_x)$ and $(v_y, q_y)$ and zeroes out the uncontrollable clock states $(\cos\Omega t, \sin\Omega t)$.

Statement 7 (Stability, Non-Affine Attenuation, and Non-Interference of Smooth Defect Pullback). Under Eq. (25) with gain $\kappa_d \in [0, 1)$ and channel gain ratio $\rho := \alpha_{\mathrm{true}} / \hat{\alpha} > 0$:

1. The algebraic return-difference denominator satisfies $(1 - \kappa_d) + \kappa_d \rho > 0$ for every $\rho > 0$. In quasi-steady state ($\omega \ll \min(\sqrt{\omega_d L}, \omega_c)$), the physical force error contracts to

$$
v_{\mathrm{actual}} - v_{\mathrm{nom}} = \frac{1 - \kappa_d}{(1 - \kappa_d) + \kappa_d \rho} \Bigl((\rho - 1) v_{\mathrm{nom}} + \Delta f_{\mathrm{nl}}(x, \alpha \odot u_{\mathrm{cmd}}) + w_{\mathrm{ext}}\Bigr), \tag{27}
$$

attenuating both non-affine actuator distortion and transient $\hat{\alpha}$ lag by a factor of $(1 - \kappa_d)^{-1}$ (20 times at $\kappa_d = 0.95$) without discontinuous switching.
2. Adding $-\kappa_d \hat{d}_{\mathrm{ctrl}} - \kappa_s \gamma s_{\mathrm{sync}}$ to the command law leaves the Fisher channel isolation equation $y_{\mathrm{ac}} = \Phi_{\mathrm{ac}} \alpha_{\mathrm{true}}$ completely unchanged.
3. Computing $s_{\mathrm{sync}}$ on the observer state $\hat{x}_n$ rather than raw measurements attenuates high-frequency sensor noise by $O(L/\omega)$ above $\omega = L$.

Proof. (1) Letting $v_{\mathrm{cmd}} = B_a D(\hat{\alpha}) u_{\mathrm{cmd}}$, the quasi-steady observer defect satisfies $\hat{d}_a = (\rho - 1) v_{\mathrm{cmd}} + \Delta f_{\mathrm{nl}} + w_{\mathrm{ext}}$. Substituting $v_{\mathrm{cmd}} = v_{\mathrm{nom}} - \kappa_d \hat{d}_a$ yields $((1 - \kappa_d) + \kappa_d \rho)\hat{d}_a = (\rho - 1) v_{\mathrm{nom}} + \Delta f_{\mathrm{nl}} + w_{\mathrm{ext}}$, whose left coefficient is strictly positive for all $\kappa_d \in [0, 1)$ and $\rho > 0$. Substituting $\hat{d}_a$ into $v_{\mathrm{actual}} - v_{\mathrm{nom}} = \rho(v_{\mathrm{nom}} - \kappa_d \hat{d}_a) + \Delta f_{\mathrm{nl}} + w_{\mathrm{ext}} - v_{\mathrm{nom}}$ immediately yields Eq. (27). (2) In Eq. (21), adding $q_f = \mathcal{H}_{\omega_d}[v_{\mathrm{cmd}}]$ back to $\hat{d}_a$ cancels $v_{\mathrm{cmd}}$ identically regardless of how $u_{\mathrm{cmd}}$ was generated. (3) From Eq. (18), the observer transfer function from sensor noise $y$ to $\hat{x}_n$ is $L / (s + L)$, rolling off as $L / |s|$ for high frequencies.

---

## 5. Test Systems and Baseline Controllers

Each benchmark plant was chosen for a specific structural property tied quantitatively to the statements in Section 4, rather than for qualitative variety alone. Table 3 maps every system to its dimensions, dyad rank, stability class, input nonlinearity, and the specific modeling challenge it isolates.

Table 3: Quantitative summary of all test systems and assumption-breaking probes. Max dyad rank equals $d(d+1)/2$ from Statement 1.

| System | $n$ | $d$ | $m$ | Dyad Rank / Max | Open-Loop | Quantitative Property Tested |
| --- | --- | --- | --- | --- | --- | --- |
| S1: 2D Hopf | 2 | 2 | 3 | 3 / 3 | Limit cycle | Analytical eigenmode, isochron, and Floquet verification |
| S2: 4D AMB (Class A) | 4 | 2 | 3 | 3 / 3 | Unstable saddle | Quadratic coil force, $1/(1 - b_i^T q)^2$ gap, touchdown crash at $r=0.65$ |
| S2b: 4D AMB (Class B) | 4 | 2 | 3 | 3 / 3 | Unstable saddle | Same bearing with position sensors only ($d_y = 2 < 4$) |
| S3: 6D Duffing | 6 | 2 | 3 | 3 / 3 | Chaotic attractor | Period-doubling cascade into chaos ($\lambda_1 > 0$) under fault |
| S4: 6D Spacecraft | 6 | 3 | 4 | 4 / 6 | Neutrally damped | Higher-dim 3D attitude, dual 2-of-4 fault, 25% inertia mismatch |
| S5: 4D Hover Craft | 4 | 2 | 3 | 3 / 3 | Unstable capsize | State-rotating thrust matrix $B(q)$, near-AMS saturation ($\mu \approx 0.9$) |
| S6: 4D VDP-Duffing | 4 | 2 | 3 | 3 / 3 | Self-excited | Strong cubic/quadratic input warp $\psi(z) = z + 0.75z^3 + 0.40z^2$ |
| S7a: Square Hopf | 2 | 2 | 2 | 2 / 3 | Limit cycle | Non-overactuated ($m = d$) saturation wall at $\mu(\alpha_1) = 1$ |
| S7b: 4-Actuator Hopf | 2 | 2 | 4 | 3 / 3 ($<4$) | Limit cycle | Intentional violation of Statement 1 bound ($m > d(d+1)/2$) |
| S7c: AMB PE Sweep | 4 | 2 | 3 | 3 / 3 | Unstable saddle | Orbit radius $r_{\mathrm{ref}}: 0 \to 0.28$ (static equilibrium floor) |

### 5.1 Governing Equations of the Six Main Systems

All six systems were integrated using fourth-order Runge-Kutta steps with additive process noise and noisy state measurements at every step. Unless stated otherwise, $B_0 \in \mathbb{R}^{2\times 3}$ denotes the symmetric unit vectors at $0^\circ, 120^\circ, 240^\circ$.

#### System 1: 2D Hopf (Stuart-Landau) Oscillator

The state $x = [x_1, x_2]^T$ evolves under the supercritical Hopf normal form ($\mu_h = 0.5, \omega_h = 1.0, u_{\max} = 1.0, \Delta t = 0.01$ s):

$$
\begin{aligned}
\dot{x}_1 &= \mu_h x_1 - \omega_h x_2 - x_1(x_1^2 + x_2^2) + (B_0 D(\alpha) u_{\mathrm{cmd}})_1 + w_1, \\
\dot{x}_2 &= \omega_h x_1 + \mu_h x_2 - x_2(x_1^2 + x_2^2) + (B_0 D(\alpha) u_{\mathrm{cmd}})_2 + w_2.
\end{aligned} \tag{28–29}
$$

This system has an analytical limit cycle at $r = \sqrt{\mu_h}$ with exact frequency $\omega_h = 1.0$ and exact radial Floquet contraction rate $-2\mu_h = -1.0$, allowing direct verification of learned Koopman eigenvalues. A nominal feedforward plus Proportional-Integral (PI) controller ($k_p = 4.0, k_i = 2.5$) tracks a driven circular orbit demanding 65% of the healthy Attainable Moment Set inradius under 0.015 measurement noise.

#### System 2: 4D Active Magnetic Bearing Rotor (Class A and Class B)

Following standard magnetic bearing modeling [18], the dimensionless rotor displacement $q = [q_x, q_y]^T / g_0$ and velocity $v = \dot{q}$ (with $u_{\max} = 0.90$, $\kappa = 1.4$, $c = 0.20$, and $\Delta t = 0.005$ s) obey:

$$
\dot{q} = v, \qquad \dot{v} = \sum_{i=1}^{3} \kappa \frac{(1 + \alpha_i u_{\mathrm{cmd}, i})^2}{(1 - b_i^T q)^2}\, b_i - c v + f_{\mathrm{grav}} + w_{\mathrm{ext}}(t). \tag{30}
$$

Linearizing around $q = 0, u = 0$ reveals destabilizing magnetic stiffness $+3\kappa q = +4.2 q$, meaning the rotor drifts exponentially into the auxiliary backup wall ($r_{\mathrm{crash}} = 0.65$) without active feedback. A nominal Proportional-Integral-Derivative (PID) bearing controller ($k_p = 15.0, k_d = 6.0, k_i = 5.0$) tracks a circular spindle orbit ($r_{\mathrm{ref}} = 0.28, \Omega = 1.8$ rad/s) under radial gravity load $f_{\mathrm{grav}} = [0, -0.45]^T$. In Class B (System 2b), velocity sensors are removed entirely; the nominal PID uses a band-limited numerical derivative while the parallel-space model receives only noisy 2D positions ($W = 5$, delay stride 3 steps, $\tau = 0.015$ s).

#### System 3: 6D Driven Coupled Double-Well Duffing Oscillator

The mechanical state $(q_x, q_y, v_x, v_y)$ is augmented by the harmonic forcing clock $(\cos\Omega t, \sin\Omega t)$ into a 6D autonomous state ($\delta_x = 0.25, \delta_y = 0.28, \omega_y = 1.15, k_c = 0.35, \gamma_x = 0.50, \gamma_y = 0.30, \Omega = 1.20, b_g = 1.25, \Delta t = 0.01$ s):

$$
\begin{aligned}
\dot{v}_x &= -\delta_x v_x + q_x - q_x^3 - k_c q_x q_y^2 + \gamma_x \cos(\Omega t) + (b_g B_0 D(\alpha) u_{\mathrm{cmd}})_1 + w_1, \\
\dot{v}_y &= -\delta_y v_y - \omega_y^2 q_y - k_c q_x^2 q_y + \gamma_y \sin(\Omega t) + (b_g B_0 D(\alpha) u_{\mathrm{cmd}})_2 + w_2.
\end{aligned} \tag{31–32}
$$

Without adequate restoring control, these parameters place the oscillator inside the Holmes chaotic double-well regime [19]. A nominal Proportional-Derivative (PD) controller ($k_p = 0.55, k_d = 0.14$) stabilizes a period-1 orbit around the right potential well ($q_{x,r} = 1.0 + 0.35\cos\Omega t$, $q_{y,r} = 0.35\sin\Omega t$).

#### System 4: 6D Rigid-Body Spacecraft Attitude (4 Pyramid Reaction Wheels)

Attitude is represented by Modified Rodrigues Parameters $\sigma \in \mathbb{R}^3$ and body angular velocity $\omega \in \mathbb{R}^3$ [17] with four reaction wheels arranged in a regular tetrahedron ($B_{\mathrm{rw}} \in \mathbb{R}^{3\times 4}$, gain 4.2, $u_{\max} = 1.0, \Delta t = 0.01$ s) and asymmetric inertia tensor $J$ containing off-diagonal fuel-slosh products ($J_{\mathrm{diag}} = [1.4, 2.1, 0.95]$, $J_{\mathrm{off}} = [0.28, -0.22, 0.18]$):

$$
\dot{\sigma} = \frac{1}{4} B_{\mathrm{mrp}}(\sigma)\, \omega, \qquad J \dot{\omega} = -\omega \times (J \omega) - c \omega + B_{\mathrm{rw}} D(\alpha) u_{\mathrm{cmd}} + w_{\mathrm{ext}}(t), \tag{33}
$$

where $B_{\mathrm{mrp}}(\sigma) = (1 - \|\sigma\|_2^2) I_3 + 2[\sigma]_\times + 2\sigma\sigma^T$ and $c = 0.15$. The nominal attitude controller ($k_p = 36.0, k_d = 8.5, k_i = 6.0$) tracks an agile three-axis scan with incommensurate frequencies $(1.05, 1.45, 0.80)$ rad/s. To model realistic uncertainty for analytical observers, a mismatched Extended Kalman Filter is also tested using a 25% perturbed diagonal inertia matrix without off-diagonal terms.

#### System 5: 4D Planar Hover Craft With State-Rotating Thrust

This system models a hovering craft with gravitational capsize torque $g\sin(q)$ ($g = 4.6, c = 0.22, r_{\mathrm{crash}} = 0.72$ rad, $\Delta t = 0.005$ s) and a thruster effectiveness matrix $B(q)$ that rotates and warps strongly with tilt angle $q = [q_1, q_2]^T$:

$$
\dot{q} = v, \qquad \dot{v} = g\sin(q) + 0.6 \begin{bmatrix} q_1 q_2^2 \\ -q_2 q_1^2 \end{bmatrix} - c v + B(q) D(\alpha) u_{\mathrm{cmd}} + f_{\mathrm{wind}} + w_{\mathrm{ext}}(t), \tag{34}
$$

where $B(q) = 3.8\, R(0.70(q_1 - q_2))\, (B_0 \odot \max(0.45, \cos(0.75 B_0^T q)(1 + 0.45 B_0^T q)))$ and $R(\varphi)$ is a 2D rotation matrix. Combined with asymmetric crosswind bias $f_{\mathrm{wind}} = [1.45, -0.25]^T$, degrading thruster 1 to $\alpha_1 = 0.12$ pushes the required force close to the Attainable Moment Set limit ($\mu \approx 0.90$).

#### System 6: 4D Strongly Non-Affine Van der Pol-Duffing Oscillator

Two coupled relaxation oscillators ($\mu_v = 1.4, \omega_0 = 1.15, \beta_d = 0.85, k_c = 0.45, b_g = 2.4, \Delta t = 0.008$ s) are driven through a strongly non-affine input warping $\psi(z) = z + 0.75 z^3 + 0.40 z^2$:

$$
\dot{v}_i = \mu_v (1 - q_i^2) v_i - \omega_0^2 q_i - \beta_d q_i^3 + k_c(q_{3-i} - q_i) + \bigl(b_g B_0 \psi(D(\alpha) u_{\mathrm{cmd}})\bigr)_i + w_i, \qquad i \in \{1, 2\}. \tag{35}
$$

This directly separates controllers that cancel non-affine input residuals smoothly from strictly affine estimators.

### 5.2 Baseline Controllers Compared

Across Systems 1 through 7, the spectral parallel-space controller (PS-NLD v2) was benchmarked against six reference controllers:

1. Blind Nominal Controller: applies $u_{\mathrm{base}}$ directly without fault compensation.
2. Disturbance Observer with Sliding Mode Control (DOB-SMC) [12]: uses exact analytical plant equations to estimate lumped force mismatch and injects a robust high-gain switching term through the nominal pseudoinverse $B^+$. It does not isolate individual actuator faults.
3. Stitched Recursive Least Squares (Stitched RLS): mimics a conventional two-stage architecture where a residual detector triggers an online forgetting-factor least-squares estimator once tracking error exceeds a threshold, switching into redistributed allocation after convergence.
4. Analytical Extended Kalman Filter with Redistributed Pseudo-Inverse (EKF-RPI): augments the exact analytical plant equations with $m$ actuator effectiveness states and $n_w$ disturbance states, running full covariance propagation of size $(n + m + n_w)^2$ at every step. Both exact-plant and model-mismatched variants were tested.
5. Dense Koopman Pipeline (Track 1 SCAKD-PF): the earlier unstructured dense Koopman model trained on the exact same healthy datasets.
6. Known-Fault Oracle (Oracle RPI): an idealized upper bound given the exact true effectiveness $\alpha(t)$ and analytical linearized $B$ matrix at every instant, with no estimation delay.

---

## 6. Experimental Results and Analysis

All closed-loop benchmark metrics reported below are 5-seed Monte Carlo averages (with an additional 10-seed check on the 4D Active Magnetic Bearing) drawn directly from the saved experiment logs.

### 6.1 Spectral Discovery and Chaos Suppression (Systems 1 and 3)

On System 1 (2D Hopf oscillator), the spectral parallel-space model (6552 parameters, 25.6 KB in 32-bit floats) learned the input matrix to 5.33% relative error from noisy healthy trajectories alone. As shown in Figure 3, the Real-Jordan generator automatically recovered the fundamental limit-cycle frequency $\omega = 1.017$ (analytical value 1.000) and two real contracting eigenvalues at $-1.000$ and $-0.995$ (matching the exact analytical Hopf radial contraction rate $-2\mu_h = -1.000$). The phase of the dominant complex eigenfunction formed a smooth radial isochron pinwheel around the origin, and the isostable Lyapunov function $V_{\mathrm{iso}}(x)$ built from the contracting real modes satisfied $\dot{V}_{\mathrm{iso}} < 0$ on 93.9% of the phase-plane annulus. In live ramp-fault tests (Iteration 3), the online estimated authority margin $\hat{\mu}(t)$ correlated with the exact oracle margin at $R = 0.9745$, while reducing post-ramp isostable Lyapunov energy by a factor of 22.4 (0.00848 down to 0.00038).

![Learned spectral parallel-space structure on System 1 (2D Hopf oscillator)](figures/fig01_hopf_spectral.png)

Figure 3: Learned spectral parallel-space structure on System 1 (2D Hopf oscillator) trained purely on noisy healthy trajectories. (a) Learned Koopman eigenvalues compared against the exact Hopf frequency; (b) phase contours (isochrons) of the dominant complex mode; (c) isostable Lyapunov energy landscape; (d) verification of negative unforced Lie derivative across 93.9% of the phase-plane annulus.

On System 3 (6D driven double-well Duffing oscillator), the spectral model (9268 parameters, 36.2 KB) learned the input matrix to 2.04% error and automatically recovered the forcing frequency ($\Omega = 1.20$), transverse frequency ($\omega_y = 1.15$), and second harmonic ($2\Omega = 2.40$). Figure 4 presents a 25-point effectiveness sweep from $\alpha_1 = 1.00$ down to 0.15. Under blind nominal control, weakening actuator 1 triggers a full period-doubling cascade into cross-well chaos, with strictly positive maximal Lyapunov exponent on 13 of the 25 points (peaking at $\lambda_1 = +0.103$). Under the spectral parallel-space controller, 0 of the 25 points enter chaos ($\lambda_1 \le -0.187$ everywhere), maintaining a regular period-1 orbit in agreement with Statement 6.

In 5-seed noisy ramp tests to $\alpha_1 = 0.25$, blind control produced 100% chaos ($\lambda_1 = +0.061$, RMS 1.048). Version 1 suppressed chaos ($\lambda_1 = -0.213$, 0% chaos) but tracked with 1.126 RMS (matching the known-fault oracle's 1.113 RMS because nominal PD without feedforward had large steady-state phase lag). Adding smooth defect pullback and denoised contraction in Version 2 kept 0% chaos ($\lambda_1 = -0.200$), reduced post-fault RMS error to 0.0662 (roughly 17 times lower than the PD-based oracle), and cut control energy from 38.1 (oracle) down to 17.4, with 0% false alarms under step disturbances and 100% channel isolation in 6.32 s.

![Suppression of degradation-induced period-doubling and chaos on System 3 (6D Duffing)](figures/fig02_duffing_bifurcation.png)

Figure 4: Suppression of degradation-induced period-doubling and chaos on System 3 (6D driven double-well Duffing oscillator). (a) Stroboscopic Poincare section across a 25-point degradation sweep; (b) Benettin maximal Lyapunov exponent showing 13 chaotic regimes under blind control versus 0 under the spectral controller; (c) post-fault phase portrait at $\alpha_1 = 0.25$; (d) live noisy ramp-fault trajectory and estimated effectiveness $\hat{\alpha}_1(t)$.

### 6.2 Basin Stability and Smoothness Trade-Offs (Systems 1 and 2)

System 2 (4D Active Magnetic Bearing) directly tests whether a controller can preserve stability on a plant that crashes into its outer wall ($r_{\mathrm{crash}} = 0.65$) under quadratic coil forces. Using the exact same 41.0 KB healthy-trained checkpoint (10500 parameters), Figure 5 maps the $23 \times 23$ cold-start Basin Stability grid (461 initial rotor displacements inside the clearance disk) when coil 1 is already degraded to $\alpha_1 = 0.20$. Blind nominal PID survived on only 16/461 initial points (3.5%). Spectral Parallel Space Version 1 expanded the safe basin to 193/461 points (41.9%), and adding smooth defect pullback and denoised contraction in Version 2 expanded it further to 354/461 points (76.8%).

![Cold-start Menck Basin Stability maps on System 2 (4D Active Magnetic Bearing)](figures/fig03_amb_basin.png)

Figure 5: Cold-start Menck Basin Stability maps on System 2 (4D Active Magnetic Bearing) at $\alpha_1 = 0.20$ over 461 initial rotor displacements. Green cells remain bounded without touching the backup bearing wall ($r = 0.65$); red cells crash. Basin stability rises from 3.5% under blind PID to 41.9% under Version 1 and 76.8% under Version 2.

Figure 6 and Table 4 compare all controllers on Systems 1 and 2 across 5 random seeds (with a 10-seed check for Version 2 on the magnetic bearing confirming 0% crash, 0% false alarm, 100% isolation, $0.00201 \pm 0.00011$ RMS at $\alpha_1 = 0.35$, and $0.00373 \pm 0.00040$ RMS at $\alpha_1 = 0.20$).

Two honest trade-offs appear clearly in Figure 6:

1. During healthy and step-load operation on the magnetic bearing, Disturbance Observer Sliding Mode Control (DOB-SMC) reaches slightly lower RMS (0.00124 and 0.00134) than Spectral Parallel Space v2 (0.00168 and 0.00167). However, DOB-SMC achieves this by expending 71% more healthy control energy (20.56 versus 12.02) and producing 11.4 times higher command chatter (4085 versus 357 total variation), while providing 0% fault isolation. As soon as coil 1 degrades to 0.35 or 0.20, Spectral Parallel Space v2 achieves lower RMS (0.00201 and 0.00359 versus 0.00312 and 0.01231), lower energy (18.65 versus 25.89), and 5.3 times smoother control (447 versus 2359 total variation).
2. On the 2D Hopf oscillator during healthy operation, enabling fault-blended activation (disabling always-on defect pullback in Iteration 11) matches the exact known-fault oracle (0.00349 RMS, 0% false alarm). Under $\alpha_1 = 0.20$, Spectral v2 achieves 0.0118 RMS (close to the oracle 0.0112), isolating the degraded actuator in 7.30 s, which is twice as fast as the exact-equation Extended Kalman Filter (14.79 s, 0.0577 RMS).

![Head-to-head comparison on System 2 (4D AMB) and System 1 (2D Hopf)](figures/fig04_amb_hopf_comparison.png)

Figure 6: Head-to-head comparison on System 2 (4D Active Magnetic Bearing) and System 1 (2D Hopf oscillator) across 5-seed trials. (a) Magnetic bearing post-fault RMS error across step-load and ramp-fault regimes; (b) tracking error versus control input total variation at $\alpha_1 = 0.20$, with control energy annotated; (c) 2D Hopf tracking error under ramp degradation.

Table 4: Five-seed quantitative comparison on the 4D Active Magnetic Bearing (AMB) and 2D Hopf oscillator under severe ramp degradation ($\alpha_1 \to 0.20$), comparing tracking RMS, detection latency, control energy ($E_u$), and control input total variation (TV). All learned models and the Extended Kalman Filter (EKF-RPI) achieved 0% false alarms and 100% fault isolation on these two plants.

| Controller | AMB Crash | AMB RMS | AMB Lat. (s) | AMB $E_u$ | AMB TV | Hopf RMS | Hopf Lat. (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Blind Nominal | 100% | 0.69360 | -- | 34.25 | 187.1 | 0.1000 | -- |
| DOB-SMC (exact eq., no iso.) | 0% | 0.01231 | -- | 25.89 | 2359.4 | 0.0250 | -- |
| Analytical EKF-RPI (exact eq.) | 0% | 0.05120 | 4.46 | 20.97 | 411.6 | 0.0577 | 14.79 |
| Dense Koopman (SCAKD-PF) | 0% | 0.03621 | 3.42 | 23.56 | 404.3 | 0.0146 | 8.40 |
| Spectral Parallel Space v1 | 0% | 0.01906 | 3.78 | 23.35 | 413.1 | 0.0132 | 7.23 |
| Spectral Parallel Space v2 | 0% | 0.00359 | 2.64 | 18.65 | 447.4 | 0.0118 | 7.30 |
| Oracle RPI (known fault) | 0% | 0.03430 | -- | 19.76 | 491.2 | 0.0112 | -- |

### 6.3 Higher-Dimensional Spacecraft, Rotating-Thrust Craft, and Non-Affine Oscillator (Systems 4, 5, and 6)

Systems 4, 5, and 6 were designed to expose where classical baselines and the earlier dense Koopman pipeline break down.

#### System 4: 6D Spacecraft With 4 Reaction Wheels

Trained on 6 unforced coasting runs plus 18 excited healthy trajectories (8604 parameters, 33.6 KB), Spectral Parallel Space v2 learned the effective acceleration matrix $J^{-1} B_{\mathrm{rw}}$ to 1.81% relative error and recovered the physical rotational damping rates (-0.07, -0.10, -0.16 vs. analytical $-c/J_i$). On the identical dataset, the dense Koopman model stalled at 51.63% error and produced 100% false alarms on healthy runs.

Figure 7 shows the key outcomes across all controllers:

- Model mismatch fragility of analytical observers: Perturbing the Extended Kalman Filter's assumed inertia matrix by 25% (without off-diagonal fuel-slosh terms) triggered 100% false alarms on completely healthy spacecraft trajectories (MAE = 0.085).
- Simultaneous two-wheel degradation: When reaction wheels 1 and 3 degraded simultaneously to [0.25, 1.00, 0.40, 1.00], Stitched Recursive Least Squares isolated the pair on only 20% of trials (11.42 s latency). Spectral Parallel Space v2 isolated the faulty pair on 100% of trials in 5.48 s (compared to 9.43 s for exact-equation EKF-RPI), estimating final wheel health as [0.254, 0.994, 0.402, 0.986] (MAE = 0.0127 in Iteration 11, vs. 0.0726 for exact-equation EKF-RPI) with 0.0554 attitude RMS (slightly below the nominal-gain oracle's 0.0571).
- Step-torque rejection: With matched persistence ($T_{\mathrm{persist}} = 0.90$ s $\ge 1.8 / \omega_{\mathrm{dc}}$), Spectral Parallel Space v2 produced 0% false alarms on both healthy and 3D step-torque runs.

As a brief sanity check on higher-dimensional overhead, the 6D spectral model stayed compact (33.6 KB, 223.5 microseconds per step on CPU) compared to the augmented Extended Kalman Filter covariance propagation (661.6 microseconds per step).

![Results on System 4 (6D rigid-body spacecraft with 4 pyramid reaction wheels)](figures/fig05_spacecraft_3d.png)

Figure 7: Results on System 4 (6D rigid-body spacecraft with 4 pyramid reaction wheels). (a) Attitude RMS error under single-wheel and simultaneous dual-wheel faults; (b) false alarm rates under healthy and 3D step-torque runs (showing final matched-persistence calibration for Spectral v2); (c) simultaneous estimation of all four wheel effectiveness values; (d) error versus control smoothness trade-off.

#### System 5: 4D Rotating-Thrust Hover Craft

When thruster 1 degrades rapidly to $\alpha_1 = 0.12$ near the Attainable Moment Set boundary (Figure 8a–b), three standard baselines capsize on 100% of trials: Blind nominal control, Disturbance Observer Sliding Mode Control (because blind $B^+$ allocation saturates the healthy thrusters unevenly), and Stitched Recursive Least Squares (because its 2.76 s switching delay occurs too late to recover from gravitational capsize). Dense Koopman lifting avoided crashing (0%) but generated 100% false alarms and 0% isolation because it did not resolve the strongly rotating $B(q)$ field cleanly. Spectral Parallel Space v2 achieved 0% crash, 0% false alarms (healthy and step-load), 100% thruster isolation in 1.61 s (1.8 times faster than exact-equation Extended Kalman Filter with Redistributed Pseudo-Inverse at 2.86 s), and 0.0331 rad tilt RMS (lower than both exact-equation EKF-RPI at 0.0621 rad and the linearized oracle at 0.0534 rad).

#### System 6: 4D Non-Affine Van der Pol-Duffing Oscillator

Under cubic and quadratic actuator warping $\psi(z) = z + 0.75 z^3 + 0.40 z^2$ (Figure 8c–d), Stitched Recursive Least Squares missed the fault completely (0% isolation, 0.1325 RMS), dense Koopman lifting yielded 0% isolation (0.0852 RMS), and exact-equation Extended Kalman Filter lagged 13.38 s (0.1175 RMS; affine EKF lagged 17.51 s). Disturbance Observer Sliding Mode Control achieved low RMS (0.0109) only with severe chattering (1621 total variation and 8.04 energy, nearly double the baseline). Spectral Parallel Space v2 isolated the degraded channel on 100% of trials in 5.13 s with 0% step-load false alarms, 0.0266 RMS (3.6 times lower than the affine oracle 0.0966), 4.54 control energy, and 175.2 total variation (9.2 times smoother than Disturbance Observer Sliding Mode Control).

![Stress tests on System 5 (hover craft) and System 6 (non-affine Van der Pol-Duffing)](figures/fig06_vtol_and_vdp.png)

Figure 8: Stress tests on System 5 (rotating-thrust hover craft) and System 6 (strongly non-affine Van der Pol-Duffing oscillator). (a)–(b) On the hover craft at $\alpha_1 = 0.12$, blind control, DOB-SMC, and Stitched RLS crash on 100% of runs, while Spectral v2 avoids crashes with 0% false alarms and 1.61 s latency. (c)–(d) On the non-affine oscillator at $\alpha_1 = 0.20$, smooth defect pullback reduces RMS to 0.0266 without sliding-mode chatter.

### 6.4 Position-Only Sensing Without Velocity Probes (Class B Magnetic Bearing)

Figure 9 summarizes the partial-state delay-coordinate experiment on the 4D Active Magnetic Bearing (System 2b), where velocity sensors are absent and only noisy 2D rotor positions are measured (7176 parameters, 28.0 KB). After healthy-only baseline calibration ($\hat{\alpha}_{\mathrm{cal}} = [1.000, 0.986, 1.000]$), lifting raw delayed positions with a regularized state-dependent input network $B_{\mathrm{net}}(s_W)$ produced 0% false alarms on both healthy and step-load tests, reduced post-fault RMS at $\alpha_1 = 0.35$ by a factor of 4.3 (0.2188 down to 0.0511) with 100% per-coil isolation (7.56 s), and eliminated crashes completely at $\alpha_1 = 0.25$ (100% blind crash and 20% Class B v1 crash reduced to 0% across all 5 seeds, RMS 0.6964 down to 0.1338, 100% isolation in 7.40 s).

As seen in Figure 9b, Coil 1 drops first during the ramp ($t = 10$ to 18 s) so channel isolation latches accurately, although without direct velocity measurements mild cross-coupling drift appears in Coil 2 later in steady state ($t > 22$ s). At extreme degradation ($\alpha_1 = 0.20$), isolation remains 100% (7.39 s), but the position-only loop crashes because the underlying nominal PID using a band-limited numerical derivative hits its phase-lag stability limit.

![Class B delay-coordinate performance on the 4D Active Magnetic Bearing using position sensors only](figures/fig07_classB_position_only.png)

Figure 9: Class B delay-coordinate performance on the 4D Active Magnetic Bearing using position sensors only (no velocity probes). (a) Rotor displacement under $\alpha_1 \to 0.25$, avoiding the wall touchdown seen under blind position-only PID; (b) per-coil effectiveness tracking from raw delay coordinates; (c) RMS, crash rate, and isolation rate comparison across blind baseline, delay model v1, and delay model v2.

### 6.5 Controlled Assumption-Breaking Boundary Probes (System 7)

To confirm that the theoretical limits derived in Section 4 hold numerically rather than merely on paper, three controlled assumption-breaking tests were run (Figure 10):

1. Probe 7a (Square non-overactuated system, $m = d = 2$): Both Dense Koopman and Spectral Parallel Space v2 isolated the degraded channel on 100% of runs for $\alpha_1 \in [0.20, 0.70]$ (MAE = 0.014–0.016 for Spectral v2). Up to the exact Attainable Moment Set saturation wall $\mu(\alpha_1) = 1$ ($\alpha_1 \approx 0.63$), Spectral v2 held RMS flat at 0.0048. Past $\alpha_1 \approx 0.63$, no actuator redundancy exists to absorb the missing force, so every controller, including the exact oracle, climbs steeply along the saturation curve (0.0910 for Spectral v2 versus 0.1032 for oracle at $\alpha_1 = 0.20, \mu = 4.46$).
2. Probe 7b (Over-redundant dyad violation, $d = 2, m = 4 > 3$): With four symmetric bipolar actuators at $0^\circ, 45^\circ, 90^\circ, 135^\circ$, the singular values of the dyad matrix are [1.414, 1.000, 1.000, 0.000], matching Statement 1's rank-3 ceiling with exact nullspace vector $[1, -1, 1, -1]^T$. As predicted, estimates smear along this nullspace: true [0.20, 1.00, 1.00, 1.00] is estimated by Spectral v2 as [0.506, 0.810, 1.000, 0.819] (MAE = 0.170; Dense Koopman MAE = 0.217). Despite this algebraic limit, Spectral v2 still flagged the weakest actuator on 100% of trials and cut tracking RMS by a factor of 10.4 (0.0782 blind down to 0.0075).
3. Probe 7c (Persistent-excitation sweep, $r_{\mathrm{ref}} = 0.00 \to 0.28$ on 4D AMB): At pure static equilibrium ($r_{\mathrm{ref}} = 0$), constant gravity load and constant actuator loss are algebraically indistinguishable, leaving MAE = 0.264 for Spectral v2 (0.286 for Dense Koopman). Even at $r_{\mathrm{ref}} = 0$, smooth defect pullback kept 0% crashes and 0.0012 RMS. Once a modest orbit radius $r_{\mathrm{ref}} \ge 0.10$ provided directional excitation, per-coil isolation locked onto 100% with MAE = 0.051–0.072 and 0.0013–0.0030 RMS across the sweep.

![Controlled assumption-breaking boundary probes (System 7)](figures/fig08_boundary_probes.png)

Figure 10: Controlled assumption-breaking boundary probes (System 7). (a) Square system ($m = d = 2$) demonstrating exact saturation onset at $\mu(\alpha_1) = 1$ ($\alpha_1 \approx 0.63$); (b) dyad-rank limit ($d = 2, m = 4 > 3$) confirming nullspace smearing in $\hat{\alpha}$ alongside 10.4 times RMS reduction; (c) reference-orbit radius sweep showing identifiability loss at static equilibrium ($r_{\mathrm{ref}} = 0$) and clean recovery for $r_{\mathrm{ref}} \ge 0.10$.

### 6.6 Cross-System Summary

Figure 11 and Table 5 consolidate the final Iteration 11 metrics across all six full-state systems and the position-only delay model. Across all seven models simultaneously, Spectral Parallel Space v2 attained 0% false alarms on both healthy and step-load runs, 100% fault isolation on all severe fault tests, 0% crashes and 0% chaos, and 1.6 to 2.6 times shorter ramp detection time than the exact-equation Extended Kalman Filter on all five comparable systems, while staying lightweight in parameter size (25.6 to 41.0 KB) and sub-millisecond in per-step CPU evaluation as a sanity check.

![Consolidated cross-system summary from final Iteration 11 runs](figures/fig09_overall_summary.png)

Figure 11: Consolidated cross-system summary from final Iteration 11 runs. (a) Post-fault RMS normalized to the known-fault oracle across all six full-state systems; (b) ramp fault detection time compared against the exact-equation Extended Kalman Filter; (c) fault isolation and step-load false alarm rates across all seven models (6 Class A + 1 Class B).

Table 5: Master summary of Spectral Parallel Space v2 across all six full-state systems (Class A) and the position-only Active Magnetic Bearing (Class B), listing model memory, CPU time per step, post-fault RMS versus known-fault oracle, step-load false alarm rate (FA), fault isolation rate, and detection latency. All runs exhibited 0% crashes, 0% chaos, and 0% healthy false alarms. Reference EKF-Exact column lists detection latency and CPU time for the analytical Extended Kalman Filter.

| System (Worst Fault) | Size (KB) | CPU (us) | Post-Fault RMS (v2 / Orcl) | Step FA | Fault Iso. | Det. Lat. (s) | EKF-Exact Lat. (s) / CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1: 2D Hopf ($\alpha_1=0.20$) | 25.6 | 115.2 | 0.0118 / 0.0112 | 0% | 100% | 7.30 | 14.79 / 148.8 us |
| S2: 4D AMB ($\alpha_1=0.20$) | 41.0 | 119.3 | 0.0036 / 0.0343 | 0% | 100% | 2.64 | 4.46 / 186.2 us |
| S3: 6D Duffing ($\alpha_1=0.25$) | 36.2 | 117.1 | 0.0662 / 1.1133 | 0% | 100% | 6.32 | -- |
| S4: 6D Spacecraft (Dual RW) | 33.6 | 223.5 | 0.0554 / 0.0571 | 0% | 100% | 5.48 | 9.43 / 661.6 us |
| S5: 4D Hover Craft ($\alpha_1=0.12$) | 41.0 | 119.3 | 0.0331 / 0.0534 | 0% | 100% | 1.61 | 2.86 / -- |
| S6: 4D VDP-Duffing ($\alpha_1=0.20$) | 41.0 | 119.3 | 0.0266 / 0.0966 | 0% | 100% | 5.13 | 13.38 / -- |
| S2b: Pos-Only AMB ($\alpha_1=0.25$) | 28.0 | 116.8 | 0.1338 / -- | 0% | 100% | 7.40 | -- |

---

## 7. Limitations, Conclusion, and Future Work

### 7.1 Observed Boundaries and Limitations

Several concrete boundaries were identified and verified numerically during this study:

1. Persistent excitation requirement: As shown in Probe 7c, separating constant external loads from multiplicative actuator loss requires directional variation in the commanded control signal. At strict static equilibrium ($r_{\mathrm{ref}} = 0$), individual channel estimates are algebraically unidentifiable even though smooth defect pullback continues to prevent crashes.
2. Actuator redundancy ceiling: Statement 1 and Probe 7b confirm that passive bipolar channel identification hits an algebraic rank ceiling whenever $m > d(d+1)/2$. Exceeding this limit smears individual $\hat{\alpha}_i$ estimates along the dyad nullspace unless active null-space probing is introduced.
3. Offline healthy excitation quality: As seen in the spacecraft experiment (Section 3.4), training purely on tight closed-loop trajectories causes state drift and control torque to become collinear. Collecting a short mix of free-drift coasting trajectories and excited maneuvers during offline commissioning is necessary for accurate input-matrix identification.
4. Delay-space phase lag under extreme degradation: In Class B (position-only magnetic bearing), removing velocity probes leaves a relative-degree-2 delay loop where high-gain defect pullback destabilizes the rotor and where the nominal numerical-derivative PID reaches its crash limit at $\alpha_1 = 0.20$.

### 7.2 Conclusion

This project investigated whether structuring a lifted Koopman parallel space in Real-Jordan spectral form could unify actuator fault detection, channel isolation, and smooth compensation inside a single continuous-time system of differential equations while leaving the existing nominal controller untouched. Starting from an earlier unstructured dense Koopman pipeline (SCAKD) and moving through structured spectral eigenfunctions, scale-invariant Rayleigh training, zero-bias proximal Fisher estimation, and smooth residual defect pullback (PS-NLD v2), the framework was tested across six nonlinear dynamical systems, a position-only delay-embedding variant, and three assumption-breaking probes.

The empirical results show that learning only from noisy healthy telemetry can match or improve upon exact-equation analytical Extended Kalman Filters in detection speed and non-affine error rejection, while remaining lightweight (25.6 to 41.0 KB in NumPy, running in sub-millisecond time on CPU as a sanity check) and avoiding the control chattering and near-saturation capsize observed under sliding-mode disturbance observers and the switching delays observed under two-stage least-squares pipelines. At the same time, the boundary probes verify that performance remains strictly governed by physical Attainable Moment Set saturation, dyad-rank geometry, and persistent excitation.

### 7.3 Future Work

Three directions in nonlinear dynamics and machine learning follow naturally from the limitations documented above:

- Active Fisher-triggered null-space probing: When natural orbital excitation drops near static equilibrium (or when $m > d(d+1)/2$), small temporary signals strictly inside $\ker(B_\theta)$ could be injected only when the smallest eigenvalue of $M_{\mathrm{sig}}$ falls below a threshold, restoring channel identifiability without disturbing the physical trajectory.
- Spatially extended partial differential equations: Extending the parallel-space spectral structure to discretized partial differential equations exhibiting spatiotemporal chaos (such as the Kuramoto-Sivashinsky equation or coupled reaction-diffusion fields) would test how learned spectral eigenfunctions behave when continuous spectra and multiple positive Lyapunov exponents are present.
- Non-autonomous bifurcations and local spectral submanifolds: Studying how learned Koopman isostables respond near rate-induced tipping points under non-autonomous forcing, and comparing global spectral parallel-space embeddings against local nonlinear spectral submanifolds when trajectories make large excursions away from nominal attractors.

---

## 8. Software Stack and Reproducibility

All source code, simulation plants, training pipelines, and experiment scripts are publicly accessible in the project repository at https://github.com/K00LDUD3/Unified-Learned-Dynamics-AD-FTC. Offline model training was implemented in Python 3.12 using PyTorch on a CUDA-capable GPU (RTX 3060 Laptop). Online closed-loop controllers were exported to pure NumPy arrays and evaluated on CPU without PyTorch calls inside the feedback loop. Numerical integration used fourth-order Runge-Kutta schemes written directly in NumPy, spectral diagnostics used SciPy and NumPy, experiment runs and hyperparameters were logged via EXPrimitives, and all plots were generated using Matplotlib from saved experiment summaries and checkpoints.

---

## 9. References

1. B. O. Koopman, "Hamiltonian systems and transformation in Hilbert space," Proceedings of the National Academy of Sciences, vol. 17, no. 5, pp. 315–318, 1931.
2. I. Mezic, "Spectral properties of dynamical systems, model reduction and decompositions," Nonlinear Dynamics, vol. 41, no. 1, pp. 309–325, 2005.
3. A. Mauroy, I. Mezic, and J. Moehlis, "Isostables, isochrons, and Koopman spectrum for the action-angle representation of stable fixed point dynamics," Physica D: Nonlinear Phenomena, vol. 261, pp. 19–30, 2013.
4. A. Mauroy and I. Mezic, "Global stability analysis using the eigenfunctions of the Koopman operator," IEEE Transactions on Automatic Control, vol. 61, no. 11, pp. 3356–3369, 2016.
5. B. Lusch, J. N. Kutz, and S. L. Brunton, "Deep learning for universal linear embeddings of nonlinear dynamics," Nature Communications, vol. 9, art. 4950, 2018.
6. F. Takens, "Detecting strange attractors in turbulence," in Dynamical Systems and Turbulence, Warwick 1980, Lecture Notes in Mathematics, vol. 898, pp. 366–381, Springer, 1981.
7. S. L. Brunton, B. W. Brunton, J. L. Proctor, E. Kaiser, and J. N. Kutz, "Chaos as an intermittently forced linear system," Nature Communications, vol. 8, art. 19, 2017.
8. H. Arbabi and I. Mezic, "Ergodic theory, dynamic mode decomposition, and computation of spectral properties of the Koopman operator," SIAM Journal on Applied Dynamical Systems, vol. 16, no. 4, pp. 2096–2126, 2017.
9. W. Lohmiller and J.-J. E. Slotine, "On contraction analysis for non-linear systems," Automatica, vol. 34, no. 6, pp. 683–696, 1998.
10. W. C. Durham, "Constrained control allocation," Journal of Guidance, Control, and Dynamics, vol. 16, no. 4, pp. 717–725, 1993.
11. K. A. Bordignon and W. C. Durham, "Closed-form solutions to constrained control allocation problem," Journal of Guidance, Control, and Dynamics, vol. 18, no. 5, pp. 1000–1007, 1995.
12. W.-H. Chen, J. Yang, L. Guo, and S. Li, "Disturbance-observer-based control and related methods -- An overview," IEEE Transactions on Industrial Electronics, vol. 63, no. 2, pp. 1083–1095, 2016.
13. Y. Zhang and J. Jiang, "Bibliographical review on reconfigurable fault-tolerant control systems," Annual Reviews in Control, vol. 32, no. 2, pp. 229–252, 2008.
14. G. Benettin, L. Galgani, A. Giorgilli, and J.-M. Strelcyn, "Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 1: Theory," Meccanica, vol. 15, no. 1, pp. 9–20, 1980.
15. P. J. Menck, J. Heitzig, N. Marwan, and J. Kurths, "How basin stability complements the linear-stability paradigm," Nature Physics, vol. 9, no. 2, pp. 89–92, 2013.
16. S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed., Westview Press, 2015.
17. H. Schaub and J. L. Junkins, Analytical Mechanics of Space Systems, AIAA Education Series, 2003.
18. G. Schweitzer and E. H. Maslen, Eds., Magnetic Bearings: Theory, Design, and Application to Rotating Machinery, Springer, 2009.
19. P. Holmes, "A nonlinear oscillator with a strange attractor," Philosophical Transactions of the Royal Society of London A, vol. 292, no. 1394, pp. 419–448, 1979.
20. M. O. Williams, I. G. Kevrekidis, and C. W. Rowley, "A data-driven approximation of the Koopman operator: Extending dynamic mode decomposition," Journal of Nonlinear Science, vol. 25, no. 6, pp. 1307–1346, 2015.
