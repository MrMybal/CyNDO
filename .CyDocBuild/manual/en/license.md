---
id: license
title: Licenses
description: Distinguish CyNDO's MIT license from dependency and documentation notices.
section: Reference
parent: overview
order: 110
revision: 1
---

## Project license {#project}

CyNDO is distributed under the MIT license. Preserve its license text when redistributing the software. The supplied procedural example assets and model are distributed with the project under MIT.

## Components {#components}

| Component | License | Scope |
| --- | --- | --- |
| CyNNL 0.4.0 | MIT | Neural-network dependency, CPU and optional Vulkan paths; private source repository |
| volk | MIT | Vulkan entry-point loader used by CyNNL; GPU only |
| Vulkan headers | Apache-2.0 / MIT, per file | Optional GPU build dependency |
| Vulkan loader | Apache-2.0 with per-file exceptions | Optional GPU runtime supplied by the SDK/system |
| Slang compiler | Apache-2.0 WITH LLVM-exception; preserve distribution notices | Shader compilation for the optional GPU path |
| CyDoc 0.2.0 | MIT | Manual generator and distributed reader |
| marked, PrismJS, esbuild | MIT | Documentation generation dependencies; see the retained documentation notices |

The dependency list is an index, not a substitute for complete license texts. SDKs and drivers can carry additional terms. The manual's notices are stored with its `DocData/assets/licenses/` directory. CyDoc's license does not change CyNDO's license.
