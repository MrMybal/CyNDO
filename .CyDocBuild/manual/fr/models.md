---
id: models
title: Fichiers de modèles
description: Enregistrer et charger des poids .cyndo versionnés avec contrôle d’intégrité CRC32.
section: Manuel
parent: training
order: 60
sourceRevision: 1
---

## Enregistrer et charger {#files}

Incluez `cyndo/core/serializer.hpp` et liez `cyndo::core`. `saveModelToFile(model, path)` renvoie un `Status` ; `loadModelFromFile(path)` renvoie `Result<CpuGnnModel>`. Vérifiez `.ok()` avant d’accéder à une valeur. Les équivalents en mémoire sont `serializeModel()` et `deserializeModel()`.

Le fichier contient la configuration du GNN et les images des réseaux CyNNL intégrées. Il ne contient ni maillage de simulation ni scène complète. Recréez la topologie, le matériau et les colliders dans l’application hôte.

## Format v1 {#format}

Le format petit-boutiste comporte un en-tête de 64 octets, des entrées de section de 32 octets et des charges utiles alignées sur 64 octets. Les sections sont `META`, `ENCD`, `UPD0` jusqu’au nombre d’étapes de propagation configuré, puis `DECD`.

L’en-tête indique la version 1 du format et le préréglage du modèle. Des CRC32 IEEE contrôlent l’en-tête, la charge utile et chaque section. Le lecteur limite les fichiers à 1 Gio. Le CRC32 détecte la corruption ; il ne constitue pas une signature d’authenticité.

Utilisez le sérialiseur plutôt que de modifier le binaire à la main. Conservez une dépendance CyNNL compatible avec les réseaux intégrés. Gardez l’extension `.cyndo` pour distinguer ces poids des fichiers individuels `.cynnl` de CyNNL.

## Exemple fourni {#example}

`results/cyndo_balanced_mit.cyndo` est le modèle Balanced fourni. Les maillages et fichiers CSV associés sont des exemples et ne sont pas nécessaires à l’exécution. Enregistrez les nouveaux entraînements dans un autre chemin.
