---
id: benchmarks
title: Mesures et exports
description: Exporter les maillages procéduraux et comparer les coûts mesurés des solveurs.
section: Manuel
parent: overview
order: 90
sourceRevision: 1
---

## Lancer une mesure {#run}

Après la [compilation Vulkan](doc:build#vulkan), lancez depuis la racine du projet :

```sh
./build/vk-release/cyndo-bench --device "RTX 3090" --model results/cyndo_balanced_mit.cyndo --dump-meshes build/exports
```

Remplacez le filtre d’exemple par une sous-chaîne du nom de votre GPU. La commande compare les préréglages et budgets d’itérations, enregistre les horodatages GPU et exporte les sorties des scènes procédurales. Utilisez un nouveau répertoire pour vos expériences.

## Lire les résultats {#results}

Le répertoire `results/` fourni contient des CSV de temps GPU pour une NVIDIA GeForce RTX 3090 et une AMD Radeon(TM) Graphics, des courbes de convergence, un modèle Balanced et des exemples OBJ de tissus et corps souples.

Les colonnes de temps indiquent le préréglage, le moteur sélectionné, le nombre de sommets, les itérations, les millisecondes par image et par itération et les FPS équivalents. Ces FPS sont calculés à partir du temps du solveur ; ils n’incluent pas le rendu d’une application. Les horodatages GPU et les temps réels CPU couvrent des périmètres différents.

Comparez des exécutions ayant le même maillage, budget d’itérations, modèle, moteur et méthode de mesure. Le pilote, la charge du GPU, la mise en régime et la complexité des contacts influent sur les résultats. Les fichiers fournis décrivent leurs mesures et ne garantissent pas les performances sur un autre périphérique.

## Export du maillage {#mesh}

Les fichiers OBJ contiennent les positions et triangles de surface, avec les normales lorsqu’elles sont fournies. Ouvrez-les dans une visionneuse de maillages ou votre application. La simulation tétraédrique exporte sa surface ; l’OBJ n’est pas une sauvegarde de simulation volumique.
