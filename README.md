# DeepBridge2026

Projet de fin d’études — Master 2 MBDS

DeepBridge est un poste de travail de recherche pour l’analyse des angioscanners carotidiens. Il rassemble les coupes du scanner, les segmentations du lumen et de la plaque, les surfaces 3D et les mesures disponibles pour chaque côté. L’objectif est de pouvoir examiner un résultat avec ses mesures, ses contrôles qualité et sa provenance, dans une même interface en français.

## Ouvrir le projet

Deux usages sont distincts :

- **Consulter les résultats existants** : installer l’application et disposer des fichiers privés autorisés. Aucun passage dans Colab ni nouvelle inférence n’est nécessaire.
- **Analyser un nouvel examen** : préparer son manifeste, exécuter les notebooks Colab, puis importer leurs résultats dans l’application locale.

Pour une première installation, suivre le [guide Mac / Windows](docs/INSTALLATION.md). Pour une nouvelle analyse, suivre le [guide Colab](docs/GUIDE_COLAB.md).

Prérequis : Python 3.12, Node.js 22.13 ou ultérieur, Git avec Git LFS et un navigateur avec WebGL 2. L’affichage local ne nécessite ni carte NVIDIA ni clé de service LLM.

Le dépôt privé contient les trois scanners locaux et les résultats déjà obtenus. Après le clonage, exécuter `git lfs install --local` puis `git lfs pull` pour récupérer les fichiers d’imagerie et les ZIP. Les cas conservent leur état réel : les résultats complets du premier cas ne sont pas reportés sur les deux autres.

Sur macOS, depuis la racine du projet :

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[product,dev]"
.venv/bin/python -m uvicorn deepbridge.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Ouvrir [DeepBridge en local](http://127.0.0.1:5173). Sur une installation déjà prête, seules les commandes de lancement des deux serveurs sont nécessaires.

## Données et utilisation

Le dépôt privé réunit le logiciel, les trois scanners et les résultats existants : masques, surfaces, centerlines, profils de diamètre, mesures et manifestes de provenance. Les ZIP originaux de résultats Colab sont conservés à la racine, à côté des trois ZIP runners prêts à télécharger.

Les gros fichiers sont stockés avec Git LFS. Les environnements Python, dépendances Node et caches d’affichage sont reconstruits sur chaque ordinateur ; ils ne sont pas copiés depuis le Mac d’origine.

Sélectionner un examen, parcourir ses coupes, activer les segmentations, examiner les surfaces et les axes vasculaires, puis consulter les mesures gauche/droite et leurs contrôles qualité.

## Interprétation des résultats

Chaque examen conserve son propre état de traitement. L’interface présente les résultats disponibles pour le cas sélectionné, indépendamment des autres examens.

- **Imagerie** : CTA dans les trois plans, overlays, surfaces et centerlines lorsqu’ils existent pour le cas sélectionné.
- **NASCET** : estimation de recherche issue des sections physiques et d’une référence distale contrôlée. La borne d’incertitude physique n’est pas un intervalle de confiance statistique. Une catégorie qui traverse un seuil reste indéterminée.
- **ECST** : non calculable avec les preuves actuelles ; le diamètre original du bulbe n’est pas établi. Aucune conversion automatique depuis NASCET.
- **Clinique** : l’estimation d’un risque de complication exige une cible clinique définie et un modèle calibré. Les probabilités restent non estimées tant que ces conditions ne sont pas remplies.

Le code distingue les données de recherche des recommandations cliniques : `RESEARCH_ONLY`, `NOT_CLINICALLY_VALIDATED`. Une donnée manquante ou un masque non produit ne signifie pas une absence de maladie.

## Organisation

```text
DeepBridge2026/
├── README.md
├── docs/
│   ├── INSTALLATION.md          installation et utilisation Mac / Windows
│   └── GUIDE_COLAB.md           nouvelle analyse et retour des résultats
├── colab/                      notebooks non exécutés
├── config/                     configuration et gabarit de lot
├── frontend/                   interface React / TypeScript
├── scripts/                    préparation des notebooks et lanceurs
├── src/deepbridge/              API, imports vérifiés et traitement scientifique
├── tests/                      tests Python
└── pyproject.toml
```

FastAPI expose les résultats et les événements SSE. React et TanStack Query gèrent l’interface ; Cornerstone3D affiche les coupes et vtk.js les objets 3D. Les mesures viennent de Python, jamais d’un calcul dans le navigateur. Les imports vérifient l’identité du cas et les empreintes des artefacts avant de les enregistrer dans un stockage versionné.

Les scanners de `nifti_sample/`, les imports et résultats dérivés nécessaires dans `artifacts_private/`, les manifestes utiles dans `reports/` et les ZIP disponibles sont inclus dans cette installation. Les nouveaux fichiers générés restent ignorés par défaut pour éviter d’ajouter automatiquement des résultats temporaires. Les sources CAB/DICOM, le classeur Excel, les caches et les environnements ne sont pas nécessaires à la consultation et ne sont pas inclus.

## Vérifications

Dans l’environnement Python du projet :

```bash
python -m pytest -q
python -m pip check
```

Dans `frontend/` :

```bash
npm test
npm run build
```

Les tests qui exigent des preuves médicales locales sont ignorés si elles sont absentes. Un build réussi ne remplace pas la vérification du scanner, des overlays et de la 3D dans le navigateur. Les instructions Windows sont fournies dans le guide ; la validation locale a été réalisée sur macOS.

## Composants tiers et droits

Le projet utilise notamment [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) 2.18.0, [CarotidAnalyzer](https://github.com/PepeEulzer/CarotidAnalyzer), [VMTK](https://github.com/vmtk/vmtk) 1.5.0, [VTK](https://vtk.org/), [vtk.js](https://kitware.github.io/vtk-js/) et [Cornerstone3D](https://www.cornerstonejs.org/).

TotalSegmentator déclare Apache-2.0 dans les métadonnées de la distribution épinglée ; CarotidAnalyzer déclare BSD-3-Clause, au commit `4f7c7111c1f696bd257035a882badb90d0bb96ca` utilisé ici. Les licences des distributions tierces restent la référence, y compris celles de React, FastAPI, NumPy, SciPy, NiBabel, pydicom et MONAI. Aucun de ces composants n’est présenté comme une création de DeepBridge.
