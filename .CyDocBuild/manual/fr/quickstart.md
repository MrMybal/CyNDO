---
id: quickstart
title: Premier modèle
description: Entraîner un petit modèle CPU puis le relier à une simulation procédurale.
section: Manuel
parent: overview
order: 20
sourceRevision: 1
---

## Première exécution {#first-run}

Effectuez d’abord la [compilation CPU](doc:build#cpu). Lancez ces commandes depuis la racine de CyNDO ; sous Windows, utilisez `cyndo-train.exe`.

```sh
./build/cpu-release/cyndo-train --help
./build/cpu-release/cyndo-train --backend cpu --preset tiny --steps 2 --unroll 2 --grid 4 --out build/first_model.cyndo
```

L’outil affiche le préréglage, le nombre de paramètres et l’évolution de l’énergie et de la perte, puis écrit `build/first_model.cyndo`. Deux étapes permettent de découvrir le parcours ; elles ne produisent pas un modèle entièrement entraîné. Augmentez le budget d’entraînement pour les expériences pratiques.

## Utiliser le modèle {#use-model}

Chargez le fichier avec `cyndo::loadModelFromFile`, créez une scène et une `CpuNdoSession`, puis appelez `step` une fois par image de simulation. L’[exemple de simulation](doc:simulation#session) précise les durées de vie et les contrôles d’erreur nécessaires.

Le dépôt contient aussi `results/cyndo_balanced_mit.cyndo`, un modèle Balanced, ainsi que des exemples OBJ/CSV. Enregistrez les nouvelles expériences ailleurs afin de conserver les exemples fournis.

## Pour continuer {#next}

- Les [options d’entraînement](doc:training#cli) présentent les sessions longues et le choix des préréglages.
- Les [fichiers de modèles](doc:models#files) décrivent la sérialisation et la compatibilité.
- Les [mesures et exports](doc:benchmarks#run) expliquent comment générer des maillages et des mesures de temps.
- Le [dépannage](doc:troubleshooting#training) couvre les échecs courants.
