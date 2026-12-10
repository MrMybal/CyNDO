---
id: training
title: Entraîner un optimiseur neuronal
description: Choisir un préréglage et lancer un entraînement auto-supervisé CPU ou GPU.
section: Manuel
parent: overview
order: 40
sourceRevision: 1
---

## Parcours d’entraînement {#workflow}

L’entraînement utilise du tissu généré procéduralement et une perte fondée sur le potentiel incrémental physique. Aucun jeu de données externe ni trajectoire enseignante n’est nécessaire. Le réservoir de rejeu fait varier les scènes et les rigidités ; l’entraînement sur corps souples est désactivé par défaut dans `SelfSupervisedTrainConfig`.

Le réseau reçoit les caractéristiques normalisées du gradient et de l’historique, les contacts, les masques de fixation et le degré du graphe. Il ne reçoit pas de Hessienne explicite. La généralisation à un autre maillage ou matériau doit être évaluée pour votre usage.

## Options de ligne de commande {#cli}

```sh
./build/vk-release/cyndo-train --backend gpu --preset balanced --steps 300 --device "RTX 3090" --out build/balanced.cyndo
```

Pour un entraînement CPU, utilisez l’exécutable CPU et `--backend cpu`. Le filtre de périphérique est une sous-chaîne facultative du nom de GPU, sans distinction de casse.

| Option | Valeur par défaut | Rôle |
| --- | --- | --- |
| `--backend` | `auto` | `auto`, `gpu` ou `cpu` |
| `--preset` | `balanced` | `tiny`, `balanced` ou `ultra` |
| `--steps` | `200` | Nombre d’étapes d’optimisation |
| `--unroll` | `6` | Itérations déroulées ; la configuration documente l’intervalle 2–12 |
| `--grid` | `16` | Résolution du tissu par côté |
| `--lr` | `0.002` | Taux d’apprentissage |
| `--seed` | `2026` | Graine aléatoire |
| `--device` | Vide | Filtre du nom de GPU |
| `--out` | `cyndo_model.cyndo` | Chemin du modèle de sortie |

Choisissez des tailles et nombres positifs, ainsi qu’un répertoire de sortie accessible en écriture. Avec `auto`, lisez le message final pour connaître le moteur réellement utilisé. Une demande explicite `gpu` signale un échec d’initialisation au lieu de basculer silencieusement sur le CPU.

## Préréglages {#presets}

Tous les préréglages utilisent 20 caractéristiques d’entrée, 32 canaux latents et des activations SiLU.

| Préréglage | Largeur cachée | Étapes de propagation | Couches cachées | Paramètres |
| --- | --- | --- | --- | --- |
| Tiny | 32 | 2 | 2 | 13 379 |
| Balanced | 48 | 2 | 3 | 32 499 |
| Ultra | 64 | 3 | 4 | 86 851 |

Tiny convient pour découvrir le parcours avec de courtes expériences CPU. L’inférence GPU sélectionne un moteur CyNNL disponible ; les vecteurs coopératifs ne sont pas pris en charge par tous les GPU. Consultez [Vulkan](doc:vulkan#backends).

## Utiliser l’entraîneur C++ {#cpp}

Incluez `cyndo/train/trainer.hpp`, liez `cyndo::train`, renseignez `SelfSupervisedTrainConfig` et appelez `trainSelfSupervised(model, config, callback)`. Le rappel facultatif reçoit la perte, le rapport des énergies et la durée de l’étape. `TrainSummary` indique le moteur, le périphérique, le nombre de paramètres et l’historique enregistré.

Enregistrez le modèle avec l’[API de sérialisation](doc:models#files). Conservez le préréglage, la graine et les réglages d’entraînement dans vos notes d’expérience.
