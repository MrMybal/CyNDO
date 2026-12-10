# CyNDO 0.1.0

[Français](VERSION.fr.md) · [README](README.md)

## Source snapshot

This initial source distribution contains the C++20 CPU solver, optional Vulkan/Slang runtime, self-supervised trainer, procedural scenes, `.cyndo` v1 model serialization and benchmark/export tools. A Balanced model, OBJ meshes and CSV measurements are included under `results/`.

The English/French manual uses CyDoc **0.2.0**. The project version remains **0.1.0** and the required CyNNL version is **0.4.0**. These are separate component versions.

## Availability and limitations

- No packaged CyNDO executable release is provided; build from source.
- CyNNL is private. Access is required to clone it. GitHub CPU CI uses a dedicated `CYNNL_READ_TOKEN` Actions secret with read access to that repository.
- GPU execution requires a compatible Vulkan driver and Slang compiler; accelerated backends depend on hardware capabilities.
- CyNDO is a library and command-line toolset, with no graphical application or bundled engine integration.
- Example timing files represent specific runs; equivalent FPS excludes host rendering.
- Collision handling and model generalization must be evaluated for the host's meshes, materials and time steps.
- Distribute the complete `Documentation/` folder for the offline manual. GitHub's blob viewer does not execute its reader.

## Known issues

This snapshot has no separate confirmed bug-by-bug release list. Consult the [issue tracker](https://github.com/MrMybal/CyNDO/issues) for reports and provide a minimal reproducible example when filing a problem.
