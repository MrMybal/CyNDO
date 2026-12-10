# CyNDO 0.1.0

[English](VERSION.md) · [README](README.fr.md)

## État des sources

Cette distribution initiale comprend le solveur CPU C++20, le moteur Vulkan/Slang optionnel, l’entraîneur auto-supervisé, les scènes procédurales, la sérialisation des modèles `.cyndo` v1 et les outils de mesure et d’export. Un modèle Balanced, des maillages OBJ et des mesures CSV sont fournis dans `results/`.

Le manuel anglais/français utilise CyDoc **0.2.0**. La version du projet reste **0.1.0** et la version CyNNL requise est **0.4.0**. Ces versions correspondent à des composants distincts.

## Disponibilité et limites

- Aucun exécutable CyNDO prêt à installer n’est fourni ; compilez les sources.
- CyNNL est privé. Son clonage exige un accès. La CI CPU GitHub utilise un secret Actions dédié `CYNNL_READ_TOKEN` autorisé à lire ce dépôt.
- L’exécution GPU nécessite un pilote Vulkan et un compilateur Slang compatibles ; les moteurs accélérés dépendent des capacités matérielles.
- CyNDO est une bibliothèque et des outils en ligne de commande, sans application graphique ni intégration à un moteur fournie.
- Les fichiers de temps d’exemple correspondent à des exécutions précises ; les FPS équivalents excluent le rendu de l’hôte.
- La gestion des collisions et la généralisation des modèles doivent être évaluées pour les maillages, matériaux et pas de temps de l’hôte.
- Distribuez le dossier `Documentation/` complet pour le manuel hors ligne. La visionneuse de fichiers GitHub n’exécute pas son lecteur.

## Problèmes connus

Cette version des sources ne comporte pas de liste de bogues confirmés distincte. Consultez le [suivi des problèmes](https://github.com/MrMybal/CyNDO/issues) et fournissez un exemple minimal reproductible lors d’un signalement.
