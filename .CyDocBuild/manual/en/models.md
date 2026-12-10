---
id: models
title: Model files
description: Save and load versioned .cyndo weights with CRC32 integrity checks.
section: Manual
parent: training
order: 60
revision: 1
---

## Save and load {#files}

Include `cyndo/core/serializer.hpp` and link `cyndo::core`. `saveModelToFile(model, path)` returns a `Status`; `loadModelFromFile(path)` returns `Result<CpuGnnModel>`. Check `.ok()` before accessing a value. In-memory equivalents are `serializeModel()` and `deserializeModel()`.

The file contains the GNN configuration and embedded CyNNL network images. It does not contain a simulation mesh or a complete scene. Recreate topology, material and colliders in the host application.

## Format v1 {#format}

The little-endian format has a 64-byte header, 32-byte section entries and payloads aligned to 64 bytes. Sections are `META`, `ENCD`, `UPD0` through the configured message-passing stages, and `DECD`.

The header identifies format version 1 and the model preset. IEEE CRC32 values check the header, payload and individual sections. The reader caps file size at 1 GiB. CRC32 detects corruption; it is not an authenticity signature.

Use the serializer instead of editing the binary by hand. Keep the CyNNL dependency compatible with the embedded network images. Preserve the `.cyndo` extension to distinguish these weights from CyNNL's individual `.cynnl` files.

## Supplied example {#example}

`results/cyndo_balanced_mit.cyndo` is the supplied Balanced model. The accompanying result meshes and CSV files are examples, not required runtime assets. New training runs should write to a separate path.
