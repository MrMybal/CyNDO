---
id: overview
title: CyNDO
description: Compiler, entraîner et intégrer Cy Neural Deformable Optimizer.
section: Manuel
order: 0
sourceRevision: 1
---

## Rôle de CyNDO {#about}

CyNDO est une bibliothèque C++20 de simulation de tissus et de corps souples tétraédriques utilisant un optimiseur neuronal itératif. Un réseau de graphes par échange de messages propose des déplacements ; le solveur les combine avec les énergies physiques, la détection des collisions et une recherche linéaire en énergie. CyNNL 0.4.0 fournit le moteur de réseaux neuronaux.

Le projet comprend une implémentation CPU, une implémentation Vulkan/Slang optionnelle, un outil d’entraînement auto-supervisé en ligne de commande et des scènes procédurales. Il ne possède pas d’éditeur graphique. L’application hôte assure la présentation des scènes et leur intégration.

## Choisir un parcours {#workflows}

1. [Compiler les outils CPU](doc:build#cpu) pour travailler sans GPU ni SDK Vulkan.
2. [Exécuter le premier exemple](doc:quickstart#first-run) pour entraîner un petit modèle.
3. [Intégrer une simulation](doc:simulation#session) dans une application C++.
4. [Entraîner un modèle](doc:training#cli) sur des scènes de tissu procédurales.
5. [Utiliser Vulkan](doc:vulkan#integration) lorsque l’hôte gère déjà son périphérique Vulkan et ses files de commandes.

## Composants {#components}

| Cible | Alias public | Rôle |
| --- | --- | --- |
| `cyndo_core` | `cyndo::core` | Topologie, physique, GNN CPU, simulation, fichiers de modèles et solveurs de comparaison |
| `cyndo_train` | `cyndo::train` | Entraînement CPU et entraînement GPU optionnel |
| `cyndo_vk` | `cyndo::vk` | Sessions de calcul Vulkan optionnelles et shaders Slang |
| `cyndo-train` | — | Entraînement des modèles en ligne de commande |
| `cyndo-bench` | — | Comparaison des solveurs, mesures GPU et export OBJ/CSV |

La version des sources de CyNDO est **0.1.0**. Le format de modèle est en **v1**. Le lecteur de ce manuel utilise **CyDoc 0.2.0** ; cette version est distincte de celle de la bibliothèque.

Consultez les [interfaces publiques](doc:api#headers), l’[architecture](doc:architecture#solver), le [dépannage](doc:troubleshooting#build) et les [licences](doc:license#project).
