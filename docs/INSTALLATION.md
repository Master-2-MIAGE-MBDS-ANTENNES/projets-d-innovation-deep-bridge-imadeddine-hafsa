# Installation et utilisation

Ce guide concerne la consultation locale de résultats existants. Il n’installe pas les modèles de segmentation et ne demande aucune exécution dans Colab.

## Avant de commencer

Prévoir Python 3.12, Node.js 22.13 ou ultérieur avec npm, Git avec Git LFS et un navigateur récent avec WebGL 2. Réserver environ 8 Go pour les dépendances, en plus des données et du cache d’imagerie. Un GPU NVIDIA n’est pas nécessaire pour la consultation.

Installer Git LFS (`brew install git-lfs` sur macOS ; sur Windows, l’option Git LFS de Git for Windows), puis cloner le dépôt avec un compte ayant accès :

```bash
git clone https://github.com/Master-2-MIAGE-MBDS-ANTENNES/projets-d-innovation-deep-bridge-imadeddine-hafsa.git
cd projets-d-innovation-deep-bridge-imadeddine-hafsa
git lfs install --local
git lfs pull
git lfs fsck
```

Le dossier doit contenir `pyproject.toml`, `frontend/` et les trois scanners dans `nifti_sample/`. Utiliser un emplacement local qui ne soit pas synchronisé automatiquement vers un cloud. Préférer `git clone` au téléchargement « Code → Download ZIP », qui ne garantit pas la récupération des objets LFS.

## 1. Installer les dépendances

### macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[product,dev]"
cd frontend
npm ci
cd ..
```

### Windows — PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[product,dev]"
cd frontend
npm ci
cd ..
```

L’appel direct au Python de l’environnement évite de modifier la politique d’exécution PowerShell. Ne pas copier le dossier `.venv` ou `node_modules` d’une autre machine : ils doivent être installés sur la machine cible.

## 2. Vérifier les données récupérées

Les examens et résultats déjà calculés peuvent être consultés sans relancer les modèles.

Les fichiers ci-dessous sont déjà inclus dans le dépôt privé. `git lfs pull` récupère les objets volumineux sans relancer les modèles. Conserver leurs noms et leurs chemins relatifs.

| Emplacement | Contenu utilisé |
| --- | --- |
| `nifti_sample/` | scanners sources référencés dans le manifeste |
| `reports/case_manifest.json` | registre des examens et empreintes des sources |
| `reports/clinical_data_truth.json` | état de disponibilité des données cliniques |
| `reports/post_cuda_geometry_case_*.json` | résultats et provenance des cas analysés |
| `artifacts_private/imported_second_model/` | imports vérifiés des masques lumen/plaque |
| `artifacts_private/imported_geometry/` | imports géométriques, reçus et version active |
| `artifacts_private/derived_geometry/` | centerlines validées, sections et mesures persistées |
| `artifacts_private/derived_plaque/` | résultats de plaque déjà dérivés |
| `deepbridge_cuda_private_artifacts_<case_uid>/` | dossier extrait des masques TotalSegmentator et de leur provenance |

Conserver l’ensemble des fichiers internes de ces répertoires : ne pas sélectionner seulement les masques et oublier les reçus, profils ou manifestes. Le cache `artifacts_private/viewer/` n’est pas versionné : l’application le reconstruit pour l’affichage, sans nouvelle inférence.

Les ZIP originaux de résultats Colab disponibles et les trois ZIP runners sont présents à la racine. Les résultats déjà importés ne demandent pas un nouvel import. Les dossiers DICOM/CAB, `excel/` et les anciens rapports exploratoires ne sont pas nécessaires à la consultation des résultats déjà importés et restent sur l’installation d’origine.

**Ne pas exécuter `deepbridge prepare` pour consulter les résultats existants** : cette commande reconstruit des manifestes à partir des sources. Ne pas remplacer le gabarit de lot Colab pour une simple consultation.

Après récupération complète, les trois cas doivent apparaître. Si un fichier NIfTI ne contient que quelques lignes commençant par `version https://git-lfs.github.com/spec/v1`, il s’agit d’un pointeur LFS : reprendre `git lfs pull` avant de lancer l’application.

## 3. Lancer l’application

Ouvrir deux terminaux à la racine du projet.

Terminal 1, sur macOS :

```bash
.venv/bin/python -m uvicorn deepbridge.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Ou sur Windows :

```powershell
.\.venv\Scripts\python.exe -m uvicorn deepbridge.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Terminal 2, sur les deux systèmes :

```bash
cd frontend
npm run dev -- --host 127.0.0.1
```

Ouvrir [l’application](http://127.0.0.1:5173). L’API doit répondre sur [son point de santé](http://127.0.0.1:8000/api/health). Laisser les deux terminaux ouverts ; `Ctrl+C` arrête chaque serveur. Ne pas exposer les services sur toutes les interfaces réseau.

## 4. Vérifier l’installation

Sélectionner le cas possédant les résultats complets, puis vérifier les trois plans du scanner, les overlays, les surfaces 3D, les centerlines et les résultats bilatéraux. Tester aussi le changement de cas : un examen non analysé doit conserver son propre état, jamais les résultats du précédent.

Une première ouverture peut demander plus de temps pour préparer le cache d’affichage. Les valeurs de recherche et les états indisponibles doivent rester identiques à ceux de l’installation d’origine.

| Symptôme | Vérification |
| --- | --- |
| Aucun examen dans la liste | présence des deux manifestes de base et des fichiers privés |
| API inaccessible | serveur du terminal 1 démarré, port 8000 disponible |
| Résultats présents mais scanner absent | NIfTI au chemin attendu, empreinte inchangée |
| Géométrie ou preuve rejetée | répertoire complet, reçus et version active conservés ; ne pas éditer les résultats pour contourner le contrôle |
| Vue 3D vide | prise en charge WebGL 2 et accélération graphique du navigateur |
| Installation frontend refusée | version de Node.js et présence du verrou `package-lock.json` |

Les tests ne remplacent pas cette vérification visuelle. Les instructions Windows sont prévues pour ce système mais ne constituent pas une validation réalisée sur un poste Windows.

## Données cliniques

Le classeur analysé contient 651 lignes non vides et 24 colonnes. La présence d’un code de liaison dans une partie du classeur ne suffit pas à définir un endpoint clinique. Les champs de complication, `AIT/AVC`, `S+` et `Arterio` n’ont pas de définition ni de temporalité suffisamment établies pour entraîner un modèle préopératoire fiable. `Patch/Eversion` est catégoriel (1/2), pas un indicateur de complication ; les informations procédurales ne doivent pas devenir des prédicteurs préopératoires.

Le logiciel ne fournit donc pas de probabilité validée de complication ou de succès. Les données médicales et de liaison ne doivent être envoyées ni à un LLM ni à une API externe pour compléter ces champs.
