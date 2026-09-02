# Exécuter DeepBridge dans Google Colab

Ce guide couvre l’ajout d’un nouveau cas autorisé, l’exécution des trois étapes et le retour des résultats dans la workstation. Colab n’est utilisé qu’après une décision explicite du propriétaire des données. Les ZIP privés et les NIfTI restent des données médicales sensibles.

## Choix du matériel

| Étape | Notebook | Matériel Colab |
| --- | --- | --- |
| TotalSegmentator | `deepbridge_totalseg_cuda.ipynb` | GPU NVIDIA |
| CarotidAnalyzer | `deepbridge_carotid_second_model.ipynb` | GPU NVIDIA |
| Géométrie VMTK | `deepbridge_geometry_vmtk.ipynb` | processeur CPU Linux |

Le TPU n’est compatible avec aucune étape de ce pipeline. Pour les deux modèles, sélectionner `Exécution > Modifier le type d’exécution`, version `2026.07`, puis un GPU NVIDIA. Le notebook vérifie toujours Python, NumPy, SciPy, PyTorch, CUDA et l’inventaire GPU réel ; le nom affiché par Colab ne suffit pas. Pour VMTK, sélectionner `Processeur (CPU)` : un GPU n’accélère pas cette chaîne VTK/VMTK.

## 1. Enregistrer un nouveau cas local

1. Déposer la série DICOM autorisée dans le répertoire DICOM défini par `config/pipeline.toml` et son NIfTI converti dans `nifti_sample/`. Ces dossiers sont ignorés par Git.
2. Vérifier que le rapport de conversion associe exactement la série source au NIfTI. La conversion DICOM vers NIfTI doit déjà avoir été réalisée et contrôlée : `prepare` n’est pas un convertisseur. Vérifier aussi la présence du classeur clinique et des chemins configurés avant de reconstruire le manifeste. Sauvegarder les manifestes existants si le poste contient déjà des examens.
3. Exécuter :

```bash
source .venv/bin/activate
deepbridge prepare
```

4. Ouvrir `reports/case_manifest.json` et relever uniquement le `case_uid`, le SHA-256 du NIfTI et le nom de fichier local du cas validé. Ne jamais utiliser le nom du patient comme alias.
5. Remplacer localement les entrées de la liste `cases` dans `config/batch_cases.json` par les valeurs issues du manifeste autorisé. Conserver l’enveloppe du fichier (`schema_version`, `batch_id`, `classification`, `cases`). Exemple de structure d’une entrée, à compléter avec les valeurs réelles :

```json
{
  "case_uid": "case_<identifiant_pseudonyme>",
  "display_alias": "cas_local_004",
  "source_nifti_filename": "case_<identifiant_pseudonyme>.nii.gz",
  "source_sha256": "<sha256_du_nifti>",
  "expected_provenance_identity": {
    "case_uid": "case_<identifiant_pseudonyme>",
    "source_sha256": "<sha256_du_nifti>",
    "totalsegmentator_version": "2.18.0",
    "resolution_mode": "native"
  },
  "status": "PENDING"
}
```

Le fichier suivi par Git contient uniquement un gabarit avec des empreintes composées de zéros ; ce n’est pas un cas exécutable. Le `case_uid` et le SHA-256 réels doivent provenir du manifeste, jamais d’un autre examen. Conserver la configuration réelle dans le stockage privé avant de remettre le gabarit public pour un commit. Les notebooks et runners destinés au lot réel contiennent sa configuration pseudonyme et ne doivent pas être publiés avec celle-ci.

## 2. Régénérer les notebooks et les runners

```bash
python scripts/render_batch_notebooks.py
python -m deepbridge.cuda_bundle
python -m deepbridge.second_model_bundle
python -m deepbridge.geometry_bundle
python -m pytest -q tests/test_batch.py tests/test_cuda_benchmark.py tests/test_second_model_bundle.py tests/test_geometry_bundle.py
```

Les trois ZIP runners sont fournis à la racine du dépôt et récupérés par `git lfs pull`. Ils contiennent uniquement du code, la configuration, la documentation et des notebooks non exécutés. Leur configuration est un gabarit : pour un nouveau lot, renseigner son manifeste et régénérer les ZIP avec les commandes ci-dessus. Leur présence ne nécessite pas de relancer les cas dont les résultats sont déjà importés.

## 3. Étape A — TotalSegmentator

1. Ouvrir un runtime Colab `2026.07` avec GPU NVIDIA.
2. Ouvrir `colab/deepbridge_totalseg_cuda.ipynb`.
3. Exécuter les sept cellules dans l’ordre.
4. À la demande, uploader uniquement `deepbridge_cuda_runner.zip`.
5. Après le préflight, uploader le nombre de NIfTI attendu par le lot. Le notebook les associe par SHA-256, jamais par ordre d’upload.
6. Télécharger pour chaque cas terminé :
   - `deepbridge_cuda_result_<case_uid>.zip` ;
   - `deepbridge_cuda_private_artifacts_<case_uid>.zip`.

La pile NumPy/SciPy/Torch préinstallée est protégée par un `pip --dry-run` contraint. Si pip prévoit de la remplacer ou si CUDA disparaît, le notebook s’arrête avant l’upload médical. TotalSegmentator reste fixé à la version `2.18.0` et à la résolution native.

## 4. Étape B — CarotidAnalyzer

1. Ouvrir un nouveau runtime Colab `2026.07` avec GPU NVIDIA.
2. Exécuter `colab/deepbridge_carotid_second_model.ipynb` dans l’ordre.
3. Uploader `deepbridge_second_model_runner.zip`.
4. À l’étape des entrées privées, uploader chaque NIfTI du lot et son ZIP privé TotalSegmentator correspondant.
5. Télécharger pour chaque cas terminé :
   - `deepbridge_carotid_result_<case_uid>.zip` ;
   - `deepbridge_carotid_private_artifacts_<case_uid>.zip`.

Le checkpoint CarotidAnalyzer et son commit sont vérifiés. Une classe vide reste explicitement absente ; aucun masque vide n’est fabriqué.

## 5. Étape C — géométrie VMTK

1. Ouvrir un nouveau runtime Colab avec `Processeur (CPU)`.
2. Exécuter `colab/deepbridge_geometry_vmtk.ipynb` dans l’ordre.
3. Uploader `deepbridge_geometry_runner.zip`, puis une paire de ZIP privés CarotidAnalyzer/TotalSegmentator pour chaque cas configuré.
4. Télécharger :
   - `deepbridge_geometry_result_<case_uid>.zip` ;
   - `deepbridge_geometry_private_artifacts_<case_uid>.zip`.

Le runner isole la gauche, la droite et les étapes VTK/VMTK dangereuses. Un crash natif devient un statut explicite et ne justifie jamais une fausse mesure. NASCET n’est émis que si la surface, la centerline, les sections et la référence distale passent tous leurs contrôles. ECST n’est pas obtenu par conversion de NASCET.

## 6. Importer les résultats sur l’ordinateur local

Copier les ZIP téléchargés à la racine du projet sans les extraire ni les renommer, puis exécuter :

```bash
deepbridge ingest-batch-results --input-dir .
```

L’import vérifie les identités, SHA-256, versions, manifestes et artefacts privés, puis crée une version immuable. Il ne relance aucun modèle. En cas d’incohérence, conserver les ZIP originaux et lire le rapport d’erreur ; ne jamais modifier manuellement un bundle pour le faire accepter.

## 7. Règles de conservation

- télécharger tous les ZIP expurgés et privés avant de fermer le runtime ;
- ne pas monter Google Drive depuis les notebooks officiels ;
- ne partager que les ZIP explicitement expurgés ;
- conserver les ZIP originaux inchangés ; les résultats existants sont inclus dans le dépôt privé, les nouvelles sorties restent ignorées par défaut ;
- ne jamais réutiliser les résultats d’un `case_uid` pour un autre ;
- conserver les sorties partielles et leurs logs : un échec honnête est une preuve utile.
