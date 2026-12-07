# Modèle toutes pistes — collecte sur le PC, entraînement sur Kaggle

Le simulateur ne peut pas tourner sur Kaggle (Windows, pas d'écran, temps réel) :
**collecte sur le PC → données envoyées (navigateur) dans un dataset Kaggle → entraînement GPU → modèle `.pt` sur le PC**.
Les modèles existants (`cnn_fast_v1.pt`, `cnn_multi_v1.pt`) ne sont jamais modifiés.

| Pistes d'entraînement | Validation (jamais entraînée) | Test final (jamais enregistrée) |
|---|---|---|
| roboracingleague_1, circuit_launch, generated_track, warehouse, warren (+ waveshare, sparkfun_avc, generated_road si l'enseignant y arrive) | mountain_track | mini_monaco |

### v1 → v2 : pourquoi v1 ne généralisait pas, ce qui change

`cnn_all_v1` (DriveNet appris de zéro sur 5 pistes, époque choisie sur ces mêmes pistes) apprenait
le décor des pistes d'entraînement. `cnn_all_v2` :
- **réseau `r18l2`** (`donkey/cnn.py` `DriveNetR`) : début de ResNet18 **pré-entraîné sur ImageNet**
  (bords, lignes, textures génériques), chaque image standardisée ; ≈ 20 ms/image sur le CPU du PC ;
- **augmentations fortes** : couleurs permutées, gris, ombres, textures du sol, zoom/rotation/décalage
  vertical, flou, rectangles masqués ;
- **choix de l'époque sur mountain_track**, jamais entraînée (`collect_all.py --phase val`) : on garde le
  modèle qui conduit le mieux sur une piste inconnue ; moyenne glissante des poids (EMA).
- mini_monaco reste le test final, jamais vu ni utilisé pour choisir quoi que ce soit.

## 1. Collecte (PC, simulateur ouvert) — ≈ 5–6 h sans surveillance

```
python tools/collect_all.py --phase noise
python tools/collect_all.py --phase val --minutes 4      # mountain_track, validation seulement
```
Pour chaque nouvelle piste : réglage de l'enseignant (`tune_teacher.py`, ≈ 20–40 min) puis
10 min d'enregistrement avec perturbations. Les 3 pistes déjà enregistrées sont sautées.

## 2. Envoi des données (navigateur, pas de clé API)

```
python tools/pack_kaggle.py
```
Puis kaggle.com → *Datasets* → **New Dataset** → glisser **tous les fichiers** de `data/kaggle_upload/`
(`index.json` + les `.npz`), nom `donkeycar-all`, *Create*. Pour la mise à jour après le round DAgger :
page du dataset → **New Version** → glisser de nouveau le dossier.

(Optionnel : `pip install kaggle` + clé API, puis `pack_kaggle.py --dataset-id <user>/donkeycar-all`
affiche les commandes `kaggle datasets create/version` pour envoyer sans navigateur.)

## 3. Entraînement (Kaggle) — ≈ 30–60 min

Kaggle → *Create* → *Import Notebook* → `kaggle/donkeycar_kaggle.ipynb`. Réglages : GPU T4 ×1 (ou P100),
Internet On, *Add Input* → le dataset `donkeycar-all`. Puis *Save Version → Save & Run All*.
Télécharger `cnn_all_v2.pt` (onglet *Output*) dans `models/`.

## 4. Test (PC)

```
python scripts/run_driver.py --driver cnn --model models/cnn_all_v2.pt --scene mini_monaco --minutes 3
python scripts/run_driver.py --driver cnn --model models/cnn_all_v2.pt --scene mountain_track --minutes 3
python scripts/run_driver.py --driver cnn --model models/cnn_all_v2.pt --scene warren --minutes 3
```

## 5. Round DAgger (corrige les erreurs du modèle) — ≈ 2 h PC + ≈ 30 min Kaggle

```
python tools/collect_all.py --phase dagger --model models/cnn_all_v2.pt --minutes 6
python tools/pack_kaggle.py
```
Puis page du dataset → *New Version* → glisser `data/kaggle_upload/`.
Sur Kaggle : ajouter aussi `cnn_all_v2.pt` comme input (petit dataset), cellule « 3 bis » → `cnn_all_v3.pt`.
