---
id: architecture
title: Solver architecture
description: Understand physical energies, graph features and guarded position updates.
section: Reference
parent: overview
order: 70
revision: 1
---

## One simulation frame {#solver}

The session predicts inertial positions, evaluates the implicit-Euler incremental potential and gradient, constructs nodal features, runs the GNN and proposes a displacement. CCD and energy line search limit the accepted step. The CPU solver can fall back to preconditioned gradient descent. After the iterations, the session updates velocities and normals.

```diagram
{"type":"flow","title":"Simulation iteration","description":"The proposed neural displacement is checked against physics before the state is updated.","nodes":[{"id":"energy","label":"Energy and gradient","x":0,"y":0},{"id":"gnn","label":"Features and GNN","x":240,"y":0},{"id":"guard","label":"CCD and line search","x":480,"y":0},{"id":"update","label":"Accept positions","x":720,"y":0}],"edges":[{"from":"energy","to":"gnn"},{"from":"gnn","to":"guard"},{"from":"guard","to":"update"}]}
```

## Physics terms {#physics}

The potential combines inertia, anisotropic StVK cloth membrane energy, quadratic isometric bending and Stable Neo-Hookean tetrahedral energy. Contact uses an IPC barrier with analytic plane/sphere/capsule colliders and spatial-hash broadphase for vertex-triangle and edge-edge self-contact. Tangential friction is optional.

For contact distance `d` below activation distance `dHat`, the barrier is `-kappa * (d - dHat)^2 * log(d / dHat)`. Choose valid initial separation and suitable material/contact settings for the scene.

## Graph network {#gnn}

The CSR graph stores one-ring neighbors and normalized inverse-rest-length weights. The 20-dimensional feature vector includes current and recent gradients, displacement history, gradient magnitudes, pin/contact indicators and inverse degree. Latent vectors have 32 channels.

Each message-passing stage combines a weighted mean and channel-wise maximum of neighbor features, followed by a residual node update. The decoder produces a three-component displacement. Per-vertex Barzilai–Borwein secant scaling uses gradient/displacement history without forming a Hessian.

## Boundaries {#boundaries}

`cyndo::core` is independent of Vulkan. `cyndo::vk` records work on host-owned resources. `cyndo::train` adds the training workflow to either configuration. The [public API guide](doc:api#headers) maps these responsibilities to headers.
