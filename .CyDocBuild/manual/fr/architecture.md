---
id: architecture
title: Architecture du solveur
description: Comprendre les énergies physiques, les caractéristiques du graphe et les déplacements contrôlés.
section: Référence
parent: overview
order: 70
sourceRevision: 1
---

## Une image de simulation {#solver}

La session prédit les positions inertielles, évalue le potentiel incrémental d’Euler implicite et son gradient, construit les caractéristiques nodales, exécute le GNN et propose un déplacement. La CCD et la recherche linéaire en énergie limitent le pas accepté. Le solveur CPU peut se replier sur une descente de gradient préconditionnée. Après les itérations, la session actualise les vitesses et les normales.

```diagram
{"type":"flow","title":"Itération de simulation","description":"Le déplacement neuronal proposé est contrôlé par la physique avant la mise à jour de l’état.","nodes":[{"id":"energy","label":"Énergie et gradient","x":0,"y":0},{"id":"gnn","label":"Caractéristiques et GNN","x":240,"y":0},{"id":"guard","label":"CCD et recherche linéaire","x":480,"y":0},{"id":"update","label":"Accepter les positions","x":720,"y":0}],"edges":[{"from":"energy","to":"gnn"},{"from":"gnn","to":"guard"},{"from":"guard","to":"update"}]}
```

## Termes physiques {#physics}

Le potentiel combine l’inertie, l’énergie de membrane StVK anisotrope du tissu, la flexion isométrique quadratique et l’énergie tétraédrique Stable Neo-Hookean. Le contact utilise une barrière IPC avec des colliders analytiques plan/sphère/capsule et une phase large par hachage spatial pour les auto-contacts sommet-triangle et arête-arête. Le frottement tangentiel est optionnel.

Pour une distance de contact `d` inférieure à la distance d’activation `dHat`, la barrière vaut `-kappa * (d - dHat)^2 * log(d / dHat)`. Choisissez une séparation initiale valide et des réglages de matériau et de contact adaptés à la scène.

## Réseau de graphes {#gnn}

Le graphe CSR stocke les voisins immédiats et les poids normalisés inverses des longueurs au repos. Les 20 caractéristiques comprennent les gradients actuel et récents, l’historique des déplacements, les amplitudes de gradient, les indicateurs de fixation et de contact et l’inverse du degré. Les vecteurs latents possèdent 32 canaux.

Chaque étape de propagation combine une moyenne pondérée et un maximum par canal des voisins, puis une mise à jour nodale résiduelle. Le décodeur produit un déplacement à trois composantes. La mise à l’échelle sécante de Barzilai–Borwein par sommet utilise l’historique des gradients et déplacements sans former de Hessienne.

## Séparation des composants {#boundaries}

`cyndo::core` est indépendant de Vulkan. `cyndo::vk` enregistre les calculs sur les ressources de l’hôte. `cyndo::train` ajoute l’entraînement aux deux configurations. Le [guide de l’API publique](doc:api#headers) relie ces responsabilités aux en-têtes.
