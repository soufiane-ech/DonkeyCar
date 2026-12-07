# Conduite autonome multi-pistes par apprentissage par imitation (DonkeyCar)

**Équipe** : Soufiane ECH-CHAFIY, Khadija EL MRABET, Rachid ABDELOUALI, Jihane JRA
**Encadrant** : Reda DEHAK

Un réseau convolutif conduit la voiture du simulateur DonkeyCar à partir de la **seule image
de la caméra et de la vitesse** (direction, accélération, frein). Il apprend en imitant un
autopilote « enseignant » qui, lui, connaît le tracé de la piste. Objectif : un pilote unique
rapide et précis sur tous les circuits, qui **généralise à des circuits jamais vus**.

**Rapport : [report/rapport_donkeycar.pdf](report/rapport_donkeycar.pdf)** (7 pages).

## Résultats principaux

Évaluation en boucle fermée, 2 min par circuit : tours propres / sorties de piste.

| Modèle | robo-racing | circuit launch | gen. track | warehouse | warren | mini_monaco (test, jamais vu) |
|---|---|---|---|---|---|---|
| Enseignant (référence) | 7/0 | 8/0 | 7/0 | 8/1 | 6/0 | – |
| `cnn_multi_v1` (3 pistes) | 7/0 | 7/0 | 8/0 | 0/36 | 6/3 (jamais vu) | **4/1** |
| `cnn_all_v3_s0` (8 pistes, GPU) | 7/0 | 7/0 | 6/4 | **7/1** | **6/0** | non mesuré |

- `cnn_multi_v1` : modèle de référence, le seul validé sur le circuit de test.
- `cnn_all_v3_s0` : meilleur pilote sur les circuits connus.
- mountain_track (validation, route à deux voies) n'est franchi par aucun modèle (analyse dans le rapport, section 5.4).

## Structure du projet

```
report/                 rapport (PDF) + code qui génère figures et PDF
  rapport_donkeycar.pdf
  figures.py            figures (matplotlib)
  build_report.py       mise en page du PDF (reportlab), tableaux lus dans docs/experiments/eval.jsonl
donkey/                 bibliothèque
  sim_client.py         client du simulateur (commandes, images, télémétrie, tracé)
  autopilot.py          enseignant (suivi de trajectoire, profil de vitesse, freinage)
  cnn.py                prétraitement, DriveNet, variante ResNet18, pilote CNN (et ensembles a.pt+b.pt)
  recorder.py, session.py, telemetry.py, config.py, controllers.py
scripts/
  run_driver.py         conduite (enseignant ou CNN), enregistrement, bruit, DAgger, mesures
  train_cnn.py          entraînement local (CPU)
tools/
  collect_all.py        collecte multi-pistes (conduite propre, bruitée, DAgger)
  tune_teacher.py       réglage de l'enseignant par piste (recherche locale)
  pack_kaggle.py        conversion des sessions en tableaux .npz pour Kaggle
  eval_tracks.py        évaluation en boucle fermée sur tous les circuits -> eval.jsonl
kaggle/
  train_kaggle.py       entraînement GPU (DriveNet / ResNet18, augmentations, EMA, sélection d'époque)
  soup.py               fusion de modèles par moyenne des poids (model soup)
  donkeycar_kaggle.ipynb
models/
  cnn_multi_v1.pt, cnn_all_v3_s0.pt, cnn_fast_v1.pt   modèles livrés
  profiles/teacher_<piste>.json                       réglages de l'enseignant par piste
docs/
  experiments/eval.jsonl        tous les résultats de conduite (source des tableaux du rapport)
  experiments/kaggle/*.json     historiques d'entraînement
  GUIDE_COMPLET.md              guide détaillé
  HISTORIQUE_piste_unique.md    première phase du projet (une seule piste, optimisation de la vitesse)
```

Les données (`data/`, plusieurs Go) ne sont pas versionnées ; elles se régénèrent avec
`tools/collect_all.py`.

## Utilisation

Lancer le simulateur (`donkey_sim.exe`), puis :

```
conda activate donkeycar_env

# conduite par un modèle
python scripts/run_driver.py --driver cnn --model models/cnn_multi_v1.pt --scene mini_monaco --minutes 2

# évaluation sur plusieurs circuits (résultats ajoutés à docs/experiments/eval.jsonl)
python tools/eval_tracks.py --model models/cnn_all_v3_s0.pt --tracks warehouse warren

# ensemble de deux modèles (moyenne des commandes)
python tools/eval_tracks.py --model models/cnn_multi_v1.pt+models/cnn_all_v3_s0.pt

# régénérer le rapport
python report/figures.py && python report/build_report.py
```

Chaîne complète : `tools/tune_teacher.py` (réglage de l'enseignant) → `tools/collect_all.py`
(collecte) → `tools/pack_kaggle.py` (transfert) → `kaggle/train_kaggle.py` (entraînement GPU)
→ `tools/eval_tracks.py` (évaluation).
