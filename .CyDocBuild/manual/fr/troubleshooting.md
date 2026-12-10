---
id: troubleshooting
title: Dépannage
description: Résoudre les dépendances manquantes, l’initialisation GPU et le chargement des modèles.
section: Manuel
parent: overview
order: 100
sourceRevision: 1
---

## Problèmes de compilation {#build}

| Symptôme | Vérification et correction |
| --- | --- |
| CMake ne trouve pas CyNNL | Dirigez `CYNNL_DIR` vers les sources CyNNL 0.4.0, ou fournissez son paquet CMake installé. L’accès au dépôt privé de cette dépendance est nécessaire. |
| Compilateur Windows ou Ninja absent | Ouvrez un terminal développeur Visual Studio x64 et installez les outils C++/CMake. |
| Vulkan ou Slang manque pour un usage CPU | Configurez avec le préréglage `cpu-release` ou `CYNDO_ENABLE_VULKAN=OFF`. |
| Le cache désigne un autre compilateur | Utilisez un nouveau répertoire de compilation pour la nouvelle chaîne d’outils. |
| La CI GitHub ne peut pas cloner CyNNL | Le workflow utilise `CYNNL_READ_TOKEN`, un secret Actions du dépôt autorisé à lire la dépendance privée. Ne placez pas d’identifiants dans les sources. |

## Problèmes d’entraînement {#training}

Lancez `cyndo-train --help` pour vérifier l’orthographe des options. Utilisez des nombres positifs valides et choisissez un répertoire de sortie accessible en écriture. Une courte exécution vérifie le parcours d’exécution, sans établir la qualité du modèle.

Si l’initialisation GPU échoue, vérifiez le filtre de périphérique, les capacités du pilote et la configuration de compilation Vulkan. Choisissez `--backend cpu` pour une exécution CPU explicite ; lisez le message final lors d’une exécution `auto`.

## Problèmes de chargement {#models}

Vérifiez que le chemin désigne un fichier `.cyndo` complet, et non un pointeur Git LFS ou un réseau individuel `.cynnl`. Une erreur de format, de version ou de CRC indique un fichier incompatible ou endommagé. Restaurez une copie connue ou entraînez un nouveau modèle ; ne contournez pas les contrôles en modifiant les champs CRC.

## Problèmes de simulation {#simulation}

Commencez par une petite scène procédurale avec les protections par défaut. Vérifiez les indices du maillage, la géométrie au repos non dégénérée, les masses positives, la séparation initiale des contacts et la durée de vie du modèle. Revoyez le pas de temps, la rigidité et les seuils de contact si les énergies deviennent non finies ou si les replis sont nombreux.

Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNDO/issues), avec les révisions CyNDO/CyNNL, le moteur et une scène minimale sans données privées.
