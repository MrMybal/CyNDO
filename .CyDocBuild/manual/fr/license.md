---
id: license
title: Licences
description: Distinguer la licence MIT de CyNDO des notices des dépendances et du manuel.
section: Référence
parent: overview
order: 110
sourceRevision: 1
---

## Licence du projet {#project}

CyNDO est distribué sous licence MIT. Conservez son texte de licence lors de la redistribution du logiciel. Les ressources procédurales et le modèle d’exemple fournis sont distribués avec le projet sous MIT.

## Composants {#components}

| Composant | Licence | Périmètre |
| --- | --- | --- |
| CyNNL 0.4.0 | MIT | Dépendance neuronale, chemins CPU et Vulkan optionnel ; dépôt de sources privé |
| volk | MIT | Chargement des points d’entrée Vulkan utilisé par CyNNL ; GPU uniquement |
| En-têtes Vulkan | Apache-2.0 / MIT, selon le fichier | Dépendance de compilation GPU optionnelle |
| Chargeur Vulkan | Apache-2.0 avec exceptions par fichier | Exécution GPU optionnelle fournie par le SDK ou le système |
| Compilateur Slang | Apache-2.0 WITH LLVM-exception ; conserver les notices de distribution | Compilation des shaders du chemin GPU optionnel |
| CyDoc 0.2.0 | MIT | Générateur du manuel et lecteur distribué |
| marked, PrismJS, esbuild | MIT | Dépendances de génération du manuel ; voir les notices conservées |

Cette liste est un index et ne remplace pas les textes complets des licences. Les SDK et pilotes peuvent imposer d’autres conditions. Les notices du manuel se trouvent dans `DocData/assets/licenses/`. La licence de CyDoc ne modifie pas celle de CyNDO.
