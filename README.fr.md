<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNDO">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDO</strong><br><sub>Cy Neural Deformable Optimizer</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><sub>C++20 · CPU / Vulkan optionnel</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNDO — Cy Neural Deformable Optimizer</h1>

Une bibliothèque C++20 indépendante du moteur pour simuler des tissus et des corps souples tétraédriques avec un optimiseur neuronal itératif. Elle s’adresse aux développeurs qui intègrent la simulation de déformables dans leurs applications.

> **0.1.0 · Distribution des sources**
>
> Compilez les sources avec un accès à la dépendance privée CyNNL. Aucun exécutable CyNDO prêt à installer n’est fourni. Consultez les [notes de version et limites](VERSION.fr.md).

## À propos de CyNDO

CyNDO combine l’évaluation des énergies et gradients physiques avec un réseau de graphes compact qui propose les mises à jour du solveur. La détection des collisions, la recherche linéaire en énergie et le repli CPU par descente de gradient contrôlent les pas acceptés. L’entraînement auto-supervisé utilise des scènes procédurales et l’énergie physique, sans jeu de données externe ni trajectoire enseignante.

L’application hôte fournit le rendu et gère ses ressources Vulkan pour l’API GPU optionnelle. CyNDO fournit la simulation, l’entraînement, les exemples procéduraux et les outils de mesure et d’export.

Le [manuel anglais](Documentation/Documentation.html#/en/overview) et le [manuel français](Documentation/Documentation.html#/fr/overview) utilisent **CyDoc 0.2.0**. Après clonage, ouvrez `Documentation/Documentation.html` directement depuis le disque, en conservant le répertoire `DocData/` complet à ses côtés. La visionneuse de fichiers GitHub n’exécute pas le lecteur HTML.

## Fonctionnalités

- **Tissus et corps souples** : membrane StVK anisotrope, flexion quadratique et énergies tétraédriques Stable Neo-Hookean.
- **Contacts** : colliders analytiques plan/sphère/capsule, auto-contact par hachage spatial, barrière IPC, CCD et frottement optionnel.
- **Optimisation neuronale** : caractéristiques normalisées de gradient et d’historique, agrégation de graphe CSR et préréglages Tiny/Balanced/Ultra.
- **Entraînement** : auto-supervision CPU et GPU optionnelle avec CyNNL 0.4.0.
- **Intégration** : sessions CPU, enregistrement de calculs Vulkan gérés par l’hôte, SPIR-V intégrés ou externes et fichiers `.cyndo` versionnés avec contrôles CRC32.
- **Exemples** : tissu, tissu multicouche, poutre tétraédrique et tissu plus fin et plus rigide ; maillages OBJ et mesures CSV dans [`results/`](results/).

| Cible | Alias | Rôle |
| --- | --- | --- |
| `cyndo_core` | `cyndo::core` | Topologie CPU, physique, GNN, simulation, sérialisation et solveurs de comparaison |
| `cyndo_train` | `cyndo::train` | Entraînement CPU et entraînement GPU optionnel |
| `cyndo_vk` | `cyndo::vk` | Sessions de calcul Vulkan optionnelles |
| `cyndo-train` | — | Entraînement en ligne de commande |
| `cyndo-bench` | — | Mesures et export OBJ/CSV |

| Préréglage | Largeur cachée | Étapes de propagation | Couches cachées | Paramètres |
| --- | --- | --- | --- | --- |
| Tiny | 32 | 2 | 2 | 13 379 |
| Balanced | 48 | 2 | 3 | 32 499 |
| Ultra | 64 | 3 | 4 | 86 851 |

---

## Installation

CyNDO est fourni sous forme de sources. Utilisez une chaîne C++20 sous Windows ou Linux ; le dépôt comporte des configurations de CI CPU pour ces deux systèmes. Le chemin CPU ne demande pas de SDK Vulkan. Le chemin GPU nécessite un pilote et un SDK Vulkan compatibles et un compilateur Slang.

L’accès à [CyNNL](https://github.com/MrMybal/CyNNL), un **dépôt privé**, est nécessaire. L’intégration initiale utilise CyNNL **0.4.0**, commit `e2d1a90b2505ab5409361ef04d010060493e0131`.

## Sources, compilation et bibliothèques nécessaires

### Prérequis

- CMake 3.23+, Ninja et un compilateur C++20.
- Les sources CyNNL 0.4.0 ou un paquet CMake installé compatible.
- Pour Vulkan : un SDK et un pilote compatibles et un compilateur Slang résolu par CyNNL.
- Pour régénérer le manuel uniquement : Node.js 22+ et le paquet local CyDoc 0.2.0 dans [`.CyDocBuild/`](.CyDocBuild/README.md).

### Récupérer les sources

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDO.git
cd CyNDO
```

### Compiler et lancer sur CPU

Sous Windows, utilisez un terminal développeur Visual Studio x64 et ajoutez `.exe` aux noms des exécutables.

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release
./build/cpu-release/cyndo-train --backend cpu --preset tiny --steps 2 --unroll 2 --grid 4 --out build/first_model.cyndo
```

Cette courte exécution présente la création d’un modèle ; augmentez le budget d’entraînement pour les expériences pratiques.

<details>
<summary>Compilation Vulkan, entraînement GPU et export des maillages</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release
./build/vk-release/cyndo-train --backend gpu --preset balanced --steps 300 --out build/balanced.cyndo
./build/vk-release/cyndo-bench --device "RTX 3090" --model results/cyndo_balanced_mit.cyndo --dump-meshes build/exports
```

Remplacez le filtre d’exemple par le nom de votre GPU. Les moteurs disponibles dépendent du périphérique. Pour les shaders externes, configurez `CYNDO_EMBED_SPIRV=OFF` et chargez les `.spv` générés avec `SpirvLibrary`.

</details>

Le manuel contient des exemples d’intégration, les options d’entraînement, une présentation de l’API publique et le dépannage. La [spécification d’architecture](docs/ARCHITECTURE.md) conserve l’organisation détaillée et le format des modèles. Les [CSV de mesures GPU fournis](results/) décrivent des exécutions précises ; les FPS équivalents excluent le rendu de l’application.

---

## Licence

CyNDO utilise la [licence MIT](LICENSE), y compris ses exemples procéduraux et son modèle fournis.

### Bibliothèques tierces

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) (privé) | [MIT](third_party/licenses/CyNNL.txt) | Moteur neuronal ; CPU et Vulkan optionnel |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.txt) | Chargement des points d’entrée Vulkan via CyNNL ; GPU uniquement |
| [En-têtes Vulkan](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT, selon le fichier](third_party/licenses/Vulkan-Headers.md) | Compilation GPU optionnelle |
| [Chargeur Vulkan](https://github.com/KhronosGroup/Vulkan-Loader) | [Apache-2.0 avec exceptions par fichier](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/LICENSE.txt) | Exécution GPU fournie par le système ou le SDK |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders optionnel |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Générateur du manuel et lecteur |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT conservées](Documentation/DocData/assets/licenses/) | Génération de la documentation |

Conservez les notices complètes des dépendances lors de la distribution. Ce tableau est un index ; les distributions du SDK et du système peuvent inclure d’autres composants et conditions.

## Références et liens

- [Manuel — ouvrir le lecteur HTML local](Documentation/Documentation.html#/fr/overview)
- [Notes de version et limites](VERSION.fr.md)
- [Spécification d’architecture](docs/ARCHITECTURE.md)
- [Modèle, maillages et mesures d’exemple](results/)
- [Dépôt des sources](https://github.com/MrMybal/CyNDO)
- [Suivi des problèmes](https://github.com/MrMybal/CyNDO/issues)
