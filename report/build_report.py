"""
Build report/rapport_donkeycar.pdf (research-paper layout, reportlab).
    python report/figures.py && python report/build_report.py
Tables are filled from docs/experiments/eval.jsonl and data/kaggle_upload/index.json.
"""

import json
from collections import defaultdict
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "fig"
OUT = ROOT / "report" / "rapport_donkeycar.pdf"
EVAL = ROOT / "docs" / "experiments" / "eval.jsonl"
INDEX = ROOT / "data" / "kaggle_upload" / "index.json"

R, BD, IT = "Times-Roman", "Times-Bold", "Times-Italic"
BODY = ParagraphStyle("body", fontName=R, fontSize=10.5, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", fontName=BD, fontSize=12, leading=15, spaceBefore=9, spaceAfter=4)
H2 = ParagraphStyle("h2", fontName=BD, fontSize=10.5, leading=13.5, spaceBefore=6, spaceAfter=3)
CAP = ParagraphStyle("cap", fontName=R, fontSize=9, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=9,
                     leftIndent=0.6 * cm, rightIndent=0.6 * cm)
TTL = ParagraphStyle("ttl", fontName=BD, fontSize=16.5, leading=20.5, alignment=TA_CENTER, spaceAfter=10)
AUT = ParagraphStyle("aut", fontName=R, fontSize=11, leading=14, alignment=TA_CENTER)
AFF = ParagraphStyle("aff", fontName=IT, fontSize=10, leading=13, alignment=TA_CENTER)
ABS = ParagraphStyle("abs", parent=BODY, fontSize=9.8, leading=12.6, leftIndent=1.1 * cm, rightIndent=1.1 * cm)
ABT = ParagraphStyle("abt", fontName=BD, fontSize=10, alignment=TA_CENTER, spaceAfter=3)
REF = ParagraphStyle("ref", fontName=R, fontSize=9.2, leading=11.4, leftIndent=0.6 * cm, firstLineIndent=-0.6 * cm,
                     spaceAfter=2, alignment=TA_LEFT)
CELL = ParagraphStyle("cell", fontName=R, fontSize=8.4, leading=10, alignment=TA_LEFT)
CELLC = ParagraphStyle("cellc", parent=CELL, alignment=TA_CENTER)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=0.5 * cm, bulletIndent=0.1 * cm, spaceAfter=2.5)

_fig = [0]
_tab = [0]


def P(t):
    return Paragraph(t, BODY)


def B(items):
    return [Paragraph(t, BUL, bulletText="–") for t in items]


def fig(name, width_cm, caption):
    p = FIG / name
    from PIL import Image as PI
    w, h = PI.open(p).size
    _fig[0] += 1
    img = Image(str(p), width=width_cm * cm, height=width_cm * cm * h / w)
    return [KeepTogether([Spacer(1, 2), img, Spacer(1, 3),
                          Paragraph(f"<b>Figure {_fig[0]}.</b> {caption}", CAP)])]


def table(data, widths, caption, center_from=1, fs=None):
    _tab[0] += 1
    st_cell = ParagraphStyle("c2", parent=CELL, fontSize=fs or CELL.fontSize)
    st_cellc = ParagraphStyle("c3", parent=CELLC, fontSize=fs or CELL.fontSize)
    rows = []
    for i, r in enumerate(data):
        rows.append([Paragraph(("<b>%s</b>" % c) if i == 0 else str(c), st_cellc if j >= center_from else st_cell)
                     for j, c in enumerate(r)])
    t = Table(rows, colWidths=[w * cm for w in widths], hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8)]))
    cap = Paragraph(f"<b>Tableau {_tab[0]}.</b> {caption}", CAP)
    return [KeepTogether([cap, t, Spacer(1, 8)])]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(R, 9)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
    canvas.restoreState()


# ---------------------------------------------------------------------------- data for the tables
TRACKS = ["roboracingleague_1", "circuit_launch", "generated_track", "warehouse", "warren", "waveshare",
          "sparkfun_avc", "generated_road", "mountain_track", "mini_monaco"]
SHORT = {"roboracingleague_1": "robo-<br/>racing", "circuit_launch": "circuit<br/>launch",
         "generated_track": "gen.<br/>track", "warehouse": "ware-<br/>house", "warren": "warren",
         "waveshare": "wave-<br/>share", "sparkfun_avc": "spark-<br/>fun", "generated_road": "gen.<br/>road",
         "mountain_track": "<i>moun-<br/>tain</i>", "mini_monaco": "<i>mini-<br/>monaco</i>"}


def eval_rows():
    last = {}
    for line in EVAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r["label"], r["scene"])] = r
    return last


def results_table(models):
    last = eval_rows()
    head = ["Modèle"] + [SHORT[t] for t in TRACKS]
    data = [head]
    for lab, name in models:
        row = [name]
        for t in TRACKS:
            r = last.get((lab, t))
            if r is None:
                row.append("–")
            else:
                cell = f"{r['clean_laps']}/{r['departures']}"
                row.append(f"<b>{cell}</b>" if r["clean_laps"] > 0 and r["dep_per_min"] < 2 else cell)
        data.append(row)
    return data


def speed_table(models, tracks):
    last = eval_rows()
    data = [["Piste", "Enseignant"] + [n for _, n in models]]
    for t in tracks:
        row = [t.replace("_", "_")]
        for lab in ["teacher"] + [m for m, _ in models]:
            r = last.get((lab, t))
            row.append(f"{r['best_clean_lap_s']:.2f} s ({r['mean_speed']:.2f})" if r and r["best_clean_lap_s"] else "–")
        data.append(row)
    return data


def data_table():
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    per = defaultdict(lambda: [0, 0, 0])
    for e in idx:
        k = 2 if "dagger" in e["session"] else (1 if "noise" in e["session"] else 0)
        per[e["scene"]][k] += e["frames"]
    data = [["Piste", "Rôle", "Conduite propre", "Conduite bruitée", "DAgger", "Total"]]
    for t in TRACKS:
        a = per.get(t, [0, 0, 0])
        role = "test" if t == "mini_monaco" else "validation" if t == "mountain_track" else "entraînement"
        data.append([t, role] + [f"{v:,}".replace(",", " ") if v else "–" for v in a]
                    + [f"{sum(a):,}".replace(",", " ") if sum(a) else "0"])
    tot = [sum(per[t][k] for t in per) for k in range(3)]
    data.append(["<b>Total</b>", ""] + [f"{v:,}".replace(",", " ") for v in tot] + [f"{sum(tot):,}".replace(",", " ")])
    return data


# ---------------------------------------------------------------------------- document
def build(extra_models=()):
    models = [("cnn_multi_v1", "DriveNet, 3 pistes"), ("cnn_all_v1", "DriveNet, 5 pistes + DAgger"),
              ("ens_multi1_all1", "Ensemble des deux"), ("cnn_all_dn_strong", "DriveNet, aug. fortes*"),
              ("cnn_all_r18_cpu", "ResNet18 ImageNet*"), ("cnn_all_v3_s0", "DriveNet, 8 pistes")] + list(extra_models)
    s = []
    s += [Spacer(1, 0.2 * cm),
          Paragraph("Conduite autonome multi-pistes par apprentissage par imitation :<br/>"
                    "généralisation d'un pilote visuel à des circuits inconnus dans le simulateur DonkeyCar", TTL),
          Paragraph("Soufiane ECH-CHAFIY, Khadija EL MRABET, Rachid ABDELOUALI, Jihane JRA", AUT),
          Spacer(1, 3), Paragraph("Encadrant : Reda DEHAK", AFF), Spacer(1, 2),
          Paragraph("Décembre 2026", AFF), Spacer(1, 0.45 * cm)]
    s += [Paragraph("Résumé", ABT), Paragraph(
        "Nous étudions l'apprentissage d'un pilote automatique qui conduit une voiture dans le simulateur "
        "DonkeyCar à partir de la seule image de sa caméra frontale et de sa vitesse. Le pilote est un réseau "
        "convolutif léger entraîné par imitation d'un autopilote disposant de l'état exact du véhicule, avec "
        "perturbations de trajectoire et agrégation de données (DAgger). Contraints par un poste de travail sans "
        "GPU, nous séparons la simulation temps réel (sur le poste) et l'entraînement (sur Kaggle). Nous évaluons "
        "les modèles en conduite fermée sur dix circuits, dont deux exclus de l'entraînement : l'un sert à la "
        "sélection des modèles, l'autre de test final. Le meilleur modèle boucle sans sortie ses circuits "
        "d'entraînement avec des temps au tour 3 à 11 % supérieurs à ceux de l'autopilote et généralise à deux "
        "circuits jamais vus, dont le circuit de test ; entraîné sur huit circuits, le même réseau conduit "
        "proprement quatre d'entre eux. Nous montrons en outre que l'erreur de prédiction "
        "hors ligne sur un circuit inconnu est un mauvais critère d'arrêt de l'entraînement, et que ni "
        "l'ajout de circuits visuellement éloignés, ni un extracteur pré-entraîné sur ImageNet, ni des "
        "augmentations fortes n'ont amélioré la généralisation dans nos conditions.", ABS),
          Spacer(1, 3), Paragraph("<b>Mots-clés</b> : conduite autonome, apprentissage par imitation, DAgger, "
                                  "réseaux convolutifs, généralisation hors distribution, ensembles de modèles.", ABS),
          Spacer(1, 0.2 * cm)]

    # 1
    s += [Paragraph("1. Introduction", H1), P(
        "Apprendre à conduire à partir d'images par imitation d'un conducteur est une approche ancienne "
        "(ALVINN [1]) remise au premier plan par PilotNet [2], qui associe directement l'image de la caméra à "
        "l'angle de braquage. Sa principale faiblesse est connue : un modèle entraîné sur les états visités par "
        "l'expert accumule les erreurs dès qu'il s'écarte de ces états [3], et sa capacité à conduire sur un "
        "environnement différent de celui de l'entraînement est limitée [4]."),
          P("Le simulateur DonkeyCar [5] propose une dizaine de circuits très différents (intérieur, parking, "
            "route, pelouse, piste miniature, route de montagne). Notre objectif est un pilote unique, rapide et "
            "précis sur tous les circuits, et surtout capable de <i>généraliser</i> à des circuits non vus. "
            "Nos contributions sont : (i) une chaîne complète de collecte, d'entraînement distant et "
            "d'évaluation en boucle fermée adaptée à un matériel modeste ; (ii) une évaluation sur dix circuits "
            "avec séparation stricte entraînement / validation / test ; (iii) une analyse des facteurs qui ont "
            "amélioré ou dégradé la généralisation, dont le choix du critère d'arrêt.")]

    # 2
    s += [Paragraph("2. Environnement et contraintes", H1), P(
        "La voiture reçoit à 20 Hz une image RGB 320x240, sa vitesse, et envoie direction, accélération et "
        "frein. Le simulateur fournit aussi l'écart latéral à la ligne centrale et l'indice du segment de piste "
        "courant ; ces informations privilégiées ne sont utilisées que par l'enseignant et pour l'évaluation, "
        "jamais par le réseau. Le poste dispose d'un processeur i5-6300U (2 cœurs), de 8 Go de mémoire et "
        "d'aucun GPU. Le simulateur ne fonctionne qu'en temps réel sous Windows : collecte et évaluation sont "
        "donc réalisées sur le poste, et le réseau doit répondre en quelques millisecondes en partageant le "
        "processeur avec le simulateur. L'entraînement est déporté sur Kaggle (GPU T4 ou CPU), les données y "
        "étant transférées sous forme de tableaux prétraités (figure 1).")]
    s += fig("pipeline.png", 15.0, "Chaîne de traitement. Collecte et évaluation sur le poste local (simulation "
             "temps réel), entraînement sur Kaggle. La boucle DAgger ré-injecte les états visités par le réseau.")

    # 3
    s += [Paragraph("3. Méthode", H1), Paragraph("3.1 Enseignant", H2), P(
        "L'enseignant est un suiveur de trajectoire : il vise un point de la ligne centrale situé quelques "
        "segments en avant, corrige l'écart latéral et le cap, et règle sa vitesse cible selon la courbure à "
        "venir (freinage avant les virages). Ses paramètres (anticipation, gains, vitesses minimale et "
        "maximale) sont optimisés pour chaque circuit par recherche locale, en minimisant le temps au tour "
        "sous une contrainte d'écart latéral maximal. Le temps limite de cette recherche est exprimé en temps "
        "simulé, car certains circuits sont rendus plus lentement que le temps réel sur notre poste.")]
    s += [Paragraph("3.2 Données", H2), P(
        "Chaque échantillon associe une image, la vitesse et la commande de l'enseignant. Deux modes de collecte "
        "sont combinés. En <i>conduite bruitée</i>, une perturbation aléatoire est ajoutée à la direction "
        "appliquée tandis que l'étiquette reste la commande non perturbée : le jeu de données contient ainsi des "
        "situations de rattrapage. En <i>DAgger</i> [3], le réseau conduit et l'enseignant étiquette chaque "
        "image, ce qui couvre précisément les états où le réseau se trompe. Sur sparkfun_avc (obstacles sur la "
        "ligne centrale) et generated_road (route ouverte), l'enseignant ne réalise pas de tour sans sortie ; "
        "ces circuits sont enregistrés à vitesse modérée, les étiquettes restant valides. La composition du "
        "jeu de données est donnée au tableau 1 et un exemple d'image par circuit à la figure 2.")]
    s += table(data_table(), [3.6, 2.3, 2.5, 2.6, 2.0, 2.0],
               "Nombre d'images par circuit et par mode de collecte. mountain_track ne sert qu'à la validation ; "
               "mini_monaco n'est jamais enregistré.", center_from=2)
    s += fig("tracks.png", 15.5, "Image caméra de chaque circuit. Les pointillés délimitent la bande conservée "
             "par le prétraitement (lignes 80 à 215).")
    s += [Paragraph("3.3 Modèle", H2), P(
        "<b>Formulation.</b> Le pilote est une fonction f(I, v) = (d, a, b) qui associe à l'image I et à la "
        "vitesse v la direction d dans [-1, 1], l'accélération a dans [0, 1] et l'intensité de freinage b dans "
        "[0, 1]. La décision est prise image par image, sans mémoire, à 20 Hz. Aucune information privilégiée "
        "(position, écart à la ligne centrale) n'est fournie au réseau, ce qui le rend transposable à un véhicule "
        "réel ne disposant que d'une caméra et d'un odomètre."),
          P("<b>Prétraitement.</b> L'image 320x240 est recadrée entre les lignes 80 et 215 puis réduite à 160x64 "
            "(figure 3). Le recadrage retire le ciel et le décor, propres à chaque circuit et donc source de "
            "sur-apprentissage, ainsi que le capot du véhicule, constant et sans information. La résolution "
            "160x64 conserve le rapport d'aspect de la bande utile et suffit à distinguer les marquages, pour un "
            "coût de calcul compatible avec le processeur du poste. La même fonction est appelée à l'entraînement "
            "et en conduite, ce qui exclut tout écart de prétraitement entre les deux phases.")]
    s += fig("preprocessing.png", 15.0, "Prétraitement : image caméra, bande conservée (lignes 80 à 215) et "
             "entrée du réseau (160x64).")
    s += [P("<b>Architecture.</b> DriveNet (figure 4, tableau 2) reprend la structure de PilotNet [2] à "
            "taille réduite. Trois convolutions de pas 2 réduisent progressivement la résolution (64x160 vers "
            "8x20) en augmentant le nombre de canaux (24, 32, 48), puis deux convolutions 3x3 de pas 1 combinent "
            "les motifs sans perdre de résolution. Chaque convolution est suivie d'une normalisation de lot, qui "
            "stabilise l'apprentissage face aux grandes différences d'éclairage entre circuits, et d'une ReLU. La "
            "carte finale (64x8x20) est <i>aplatie</i> plutôt que moyennée : la direction dépend de la "
            "<i>position</i> des bords et marquages dans l'image, information qu'un regroupement global "
            "effacerait. La vitesse normalisée (v/5) est concaténée à ce vecteur avant les couches denses, car "
            "l'accélération et le freinage dépendent de la vitesse courante, que l'image seule ne permet pas "
            "d'estimer. La première couche dense concentre 91 % des paramètres ; un dropout de 0,3 la régularise. "
            "Les trois sorties ont des fonctions d'activation adaptées à leur domaine : tanh pour la direction, "
            "sigmoïde pour l'accélération et le freinage. Le freinage est traité en régression (intensité) "
            "plutôt qu'en classification binaire, ce qui reproduit les freinages partiels de l'enseignant.")]
    s += fig("architecture.png", 16.0, "Architecture de DriveNet. Sous chaque bloc : dimensions de la sortie "
             "(canaux x hauteur x largeur). Face avant d'un bloc : plan image ; profondeur : nombre de canaux. "
             "La vitesse est concaténée au vecteur aplati ; la couche dense 100 est suivie d'un dropout de 0,3.")
    s += table([["Couche", "Noyau / pas", "Sortie", "Paramètres"],
                 ["Entrée (image normalisée dans [0, 1])", "–", "3 x 64 x 160", "–"],
                 ["Conv. 1 + BN + ReLU", "5x5 / 2", "24 x 32 x 80", "1 872"],
                 ["Conv. 2 + BN + ReLU", "5x5 / 2", "32 x 16 x 40", "19 296"],
                 ["Conv. 3 + BN + ReLU", "3x3 / 2", "48 x 8 x 20", "13 968"],
                 ["Conv. 4 + BN + ReLU", "3x3 / 1", "64 x 8 x 20", "27 840"],
                 ["Conv. 5 + BN + ReLU", "3x3 / 1", "64 x 8 x 20", "37 056"],
                 ["Aplatissement + vitesse", "–", "10 241", "–"],
                 ["Dense + ReLU + dropout 0,3", "–", "100", "1 024 200"],
                 ["Dense + ReLU", "–", "50", "5 050"],
                 ["Dense (tanh / sigmoïde / sigmoïde)", "–", "3", "153"],
                 ["<b>Total</b>", "", "", "<b>1 129 435</b>"]],
                [6.2, 2.4, 3.0, 2.6], "Détail des couches de DriveNet.", center_from=1)
    s += [P("<b>Coût d'inférence.</b> Avec 1,13 million de paramètres, une décision prend 8 ms sur le "
            "processeur du poste (16 ms lorsque le simulateur le sollicite), soit une large marge par rapport à "
            "la période de 50 ms ; cette marge permet de faire conduire plusieurs réseaux simultanément "
            "(section 5.2). La variante pré-entraînée évaluée en section 5 remplace les convolutions par les "
            "couches d'un ResNet18 [6] appris sur ImageNet jusqu'au deuxième étage (128 x 8 x 20), avec "
            "standardisation de chaque image ; elle coûte 15 ms par image après compilation TorchScript.")]
    s += [Paragraph("3.4 Entraînement", H2), P(
        "La fonction de coût est l'erreur quadratique sur la direction, plus 0,5 fois celle sur l'accélération "
        "et 0,1 fois celle sur le freinage, pondérée car les images de freinage sont rares. Les circuits sont "
        "échantillonnés avec le même poids, afin que les circuits les plus enregistrés ne dominent pas. Les "
        "augmentations de base sont le miroir horizontal (avec inversion de la direction, qui équilibre virages "
        "à gauche et à droite), la luminosité, le contraste, la dominante de couleur, la saturation, une bande "
        "d'ombre et un bruit de capteur. L'optimiseur est AdamW avec un taux d'apprentissage à cycle unique. "
        "La validation utilise les 15 % finaux de chaque session : une coupe temporelle évite de valider sur "
        "des images quasi identiques à celles de l'entraînement.")]

    # 4
    s += [Paragraph("4. Protocole d'évaluation", H1), P(
        "Les dix circuits sont répartis en huit circuits d'entraînement, un circuit de validation "
        "(mountain_track), utilisé uniquement pour comparer les modèles, et un circuit de test (mini_monaco), "
        "jamais utilisé pour une décision. Chaque modèle conduit deux minutes par circuit depuis la ligne de "
        "départ ; une sortie de piste ou une collision replace la voiture au départ. Nous mesurons le nombre de "
        "<i>tours propres</i> (sans sortie), le nombre de sorties, le meilleur tour et la vitesse moyenne. Une "
        "sortie est déclarée lorsque l'écart à la ligne centrale dépasse 3 m. Sur mountain_track, route à deux "
        "voies dont la ligne de référence est le marquage central, la voiture est encore sur sa voie à 3 m : le "
        "seuil y est fixé à 4 m, ce qui correspond au bord de la chaussée. Ce protocole en boucle fermée est "
        "préféré aux métriques hors ligne, dont la corrélation avec la qualité de conduite est faible [4] ; "
        "nos propres résultats le confirment (section 5.3).")]

    # 5
    s += [Paragraph("5. Expériences et résultats", H1), Paragraph("5.1 Modèles comparés", H2), P(
        "Nous comparons : DriveNet entraîné sur trois circuits en conduite bruitée ; DriveNet entraîné sur cinq "
        "circuits avec un round de DAgger ; un ensemble de ces deux réseaux ; et deux variantes entraînées sur "
        "six circuits visant explicitement la généralisation, toutes deux avec des augmentations fortes "
        "(permutation des canaux de couleur, niveaux de gris, zoom, rotation et translation verticale, textures "
        "basse fréquence, flou, masquage aléatoire) : DriveNet, et un extracteur ResNet18 [6] pré-entraîné sur "
        "ImageNet (couches jusqu'à <i>layer2</i>, 15 ms par image après compilation TorchScript). Pour ces deux "
        "variantes (*), l'époque conservée est celle qui minimise l'erreur de direction sur mountain_track.")]
    s += table(results_table([("teacher", "Enseignant")] + models),
               [3.3] + [1.33] * 9 + [1.5],
               "Résultats en boucle fermée : tours propres / sorties en deux minutes de conduite. En gras : "
               "au moins un tour propre et moins de deux sorties par minute. En italique : circuits exclus de "
               "l'entraînement (validation, test). « – » : non mesuré ; l'enseignant n'est pas défini sur le "
               "circuit de test, et sparkfun_avc et generated_road n'ont pas de réglage validé. (*) mountain_track mesuré avec le seuil de 3 m pour ces deux variantes.", fs=8.2)
    s += [P("DriveNet entraîné sur trois circuits obtient le meilleur compromis. Il ne sort jamais de ses trois "
            "circuits d'entraînement et <b>généralise à deux circuits jamais vus</b> : warren (6 tours propres, "
            "3 sorties) et le circuit de test mini_monaco (4 tours propres, 1 sortie). Ses temps au tour sont "
            "proches de ceux de l'enseignant (tableau 4). Le modèle entraîné sur cinq circuits réussit warehouse "
            "et warren mais perd circuit_launch et se dégrade sur mini_monaco : à capacité et durée "
            "d'entraînement égales, l'ajout de circuits visuellement éloignés a dilué l'apprentissage plutôt que "
            "de l'enrichir. Les variantes (*) échouent presque partout ; la section 5.3 en donne la cause."),
          P("Ces constats ont guidé le dernier modèle, <b>DriveNet entraîné sur les huit circuits</b> sur GPU "
            "(25 époques, augmentations de base, époque retenue sur la validation des circuits d'entraînement). "
            "C'est le premier modèle qui conduit proprement quatre circuits à la fois : aucune sortie "
            "sur roboracingleague_1, circuit_launch et warren, une seule sur warehouse (que cnn_multi_v1 ne "
            "franchit pas) ; il boucle aussi 6 tours sur generated_track, avec 4 sorties, avec des temps au tour proches de l'enseignant (tableau 4). La capacité et la durée "
            "d'entraînement supplémentaires ont donc supprimé la dilution observée avec cnn_all_v1. Il échoue "
            "en revanche sur mountain_track comme tous les autres modèles (section 5.4). Faute de temps, son "
            "évaluation n'a pas été menée sur waveshare, sparkfun_avc, generated_road ni sur le circuit de test : "
            "<b>cnn_multi_v1 reste le seul modèle validé sur le circuit de test</b> et constitue notre pilote "
            "de référence ; DriveNet 8 pistes est le meilleur pilote sur les circuits connus.")]
    s += table(speed_table([models[0], models[1], models[5]],
                           ["roboracingleague_1", "circuit_launch", "generated_track", "warehouse", "warren",
                            "mini_monaco"]),
               [3.6, 3.2, 3.2, 3.2, 3.2],
               "Meilleur tour propre (vitesse moyenne en m/s) de l'enseignant et des trois meilleurs modèles.")

    s += [Paragraph("5.2 Fusion de modèles", H2), P(
        "Nous avons évalué deux formes de fusion. L'<i>ensemble</i> [7] fait conduire plusieurs réseaux "
        "simultanément et moyenne leurs commandes ; DriveNet étant léger, deux réseaux tiennent en temps réel "
        "(environ 30 ms par image sur le poste chargé). L'ensemble des deux meilleurs modèles corrige l'échec de "
        "cnn_all_v1 sur circuit_launch (6 tours, 1 sortie contre 0 tour, 9 sorties), car les erreurs des deux "
        "réseaux y sont peu corrélées, mais il hérite de l'échec de cnn_multi_v1 sur warehouse et n'améliore "
        "pas mountain_track, où les deux réseaux se trompent dans le même sens. La <i>moyenne des poids</i> "
        "(« model soup » [8]) de plusieurs entraînements partageant la même initialisation a également été "
        "mise en œuvre, avec sélection gloutonne des ingrédients sur les données de validation.")]

    s += [Paragraph("5.3 Critère d'arrêt et généralisation", H2), P(
        "Pour viser la généralisation, nous avons suivi pendant l'entraînement l'erreur de direction sur "
        "mountain_track. Le phénomène est le même pour les deux architectures (figure 5) : l'erreur sur les "
        "circuits d'entraînement décroît à chaque époque, tandis que l'erreur sur le circuit inconnu atteint son "
        "minimum très tôt (époques 2 à 5) puis remonte. Arrêter l'entraînement à ce minimum semblait donc "
        "naturel. Les modèles ainsi obtenus sont pourtant <b>sous-entraînés</b> (RMSE de direction de 0,19 à "
        "0,25 sur la validation des circuits d'entraînement, contre 0,09 pour cnn_all_v1) et conduisent mal sur "
        "tous les circuits, y compris le circuit inconnu (tableau 3 : aucun tour propre sur mini_monaco). Une "
        "erreur image par image faible ne garantit pas une conduite stable : en boucle fermée, une petite erreur "
        "systématique déplace la voiture vers des états absents des données et s'amplifie, conformément à [3, 4]. "
        "Nous retenons donc l'époque sur la validation des circuits d'entraînement et comparons les modèles "
        "par leur conduite sur le circuit de validation.")]
    s += fig("curves.png", 14.5, "RMSE de direction par époque sur la validation des circuits d'entraînement "
             "(trait plein) et sur mountain_track, jamais appris (tirets). Pointillé vertical : époque retenue "
             "par le critère « circuit inconnu ».")

    s += [Paragraph("5.4 Analyse de l'échec sur mountain_track", H2), P(
        "Aucun modèle ne franchit le premier virage à droite de mountain_track, y compris avec une accélération "
        "réduite de 35 % (19 sorties contre 24). La figure 6 montre la cause : la route comporte deux voies "
        "séparées par un marquage central, et le réseau, entraîné sur des pistes délimitées par leurs bords, ne "
        "braque pas assez et dérive vers la voie de gauche jusqu'au rail de sécurité ; un reflet du soleil sur la "
        "chaussée masque de plus le marquage. Aucun circuit d'entraînement ne présente cette géométrie, "
        "generated_road étant le plus proche. Il s'agit d'un écart de distribution que ni les augmentations ni "
        "le pré-entraînement n'ont compensé.")]
    s += fig("mountain.png", 15.5, "Images vues par cnn_multi_v1 sur mountain_track avant la sortie (segment de "
             "piste et écart latéral en mètres) : la voiture dérive vers la gauche au lieu de suivre le virage.")

    # 6
    s += [Paragraph("6. Discussion et limites", H1)]
    s += B(["<b>Diversité des données.</b> Le gain de généralisation dépend surtout de la ressemblance entre "
            "circuits d'entraînement et circuits nouveaux. Ajouter des circuits très différents sans augmenter la "
            "capacité ni la durée d'entraînement a dégradé les performances sur les circuits initiaux.",
            "<b>Circuits non maîtrisés.</b> waveshare (piste miniature aux tours de 4 s), sparkfun_avc "
            "(obstacles), generated_road (route ouverte) et mountain_track restent hors de portée ; les données "
            "des trois premiers sont collectées, et la validation sur mountain_track montre qu'une route à deux "
            "voies exige des exemples de ce type.",
            "<b>Coût des expériences.</b> Chaque itération (collecte, transfert de 3 à 4 Go, entraînement, "
            "évaluation sur dix circuits) prend plusieurs heures, ce qui a limité le nombre de variantes "
            "évaluées en conduite, notamment l'effet du pré-entraînement avec le critère d'arrêt corrigé.",
            "<b>Vitesse.</b> Le pilote reproduit la vitesse de l'enseignant ; un enseignant plus rapide, optimisé "
            "par circuit, se traduirait directement par un pilote plus rapide."])

    # 7
    s += [Paragraph("7. Conclusion", H1), P(
        "Nous avons réalisé une chaîne complète de conduite autonome par imitation adaptée à un matériel sans "
        "GPU : collecte avec un enseignant et DAgger sur le poste, entraînement sur Kaggle, évaluation en boucle "
        "fermée sur dix circuits avec séparation stricte entre entraînement, validation et test. Le pilote "
        "retenu (DriveNet, 8 ms par image) boucle sans sortie ses circuits d'entraînement avec des temps proches "
        "de l'enseignant et généralise à deux circuits non vus, dont le circuit de test ; entraîné sur GPU sur "
        "huit circuits, le même réseau conduit proprement quatre circuits à la fois. Nos expériences montrent "
        "que la généralisation doit être mesurée en conduite et non par l'erreur hors ligne, et qu'elle dépend "
        "avant tout de la couverture des situations par les données d'entraînement. Les prolongements naturels "
        "sont des données ciblées sur les géométries manquantes (route à deux voies), de nouveaux rounds de "
        "DAgger, et l'évaluation complète (circuit de test compris) du modèle huit circuits et des variantes "
        "pré-entraînées avec le critère d'arrêt corrigé.")]

    s += [Paragraph("Références", H1)]
    refs = [
        "[1] D. A. Pomerleau. ALVINN: An Autonomous Land Vehicle in a Neural Network. <i>NIPS</i>, 1989.",
        "[2] M. Bojarski et al. End to End Learning for Self-Driving Cars. <i>arXiv:1604.07316</i>, 2016.",
        "[3] S. Ross, G. Gordon, D. Bagnell. A Reduction of Imitation Learning and Structured Prediction to "
        "No-Regret Online Learning. <i>AISTATS</i>, 2011.",
        "[4] F. Codevilla, A. M. López, V. Koltun, A. Dosovitskiy. On Offline Evaluation of Vision-based "
        "Driving Models. <i>ECCV</i>, 2018.",
        "[5] T. Kramer et al. gym-donkeycar : environnement OpenAI Gym pour le simulateur DonkeyCar. "
        "github.com/tawnkramer/gym-donkeycar.",
        "[6] K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. <i>CVPR</i>, 2016.",
        "[7] B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and Scalable Predictive Uncertainty "
        "Estimation using Deep Ensembles. <i>NeurIPS</i>, 2017.",
        "[8] M. Wortsman et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy "
        "without increasing inference time. <i>ICML</i>, 2022.",
    ]
    s += [Paragraph(r, REF) for r in refs]
    s += [Spacer(1, 4), Paragraph("Code et données : github.com/soufiane-ech/DonkeyCar.", REF)]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=2.0 * cm,
                            bottomMargin=2.0 * cm, title="Conduite autonome multi-pistes par apprentissage par imitation",
                            author="S. Ech-Chafiy, K. El Mrabet, R. Abdelouali, J. Jra")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("written", OUT)


if __name__ == "__main__":
    build()
