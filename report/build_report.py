"""
Build report/rapport_donkeycar.pdf (reportlab). Figures: python report/figures.py first.
    python report/build_report.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "fig"
OUT = ROOT / "report" / "rapport_donkeycar.pdf"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, spaceBefore=8,
                    spaceAfter=5, textColor=colors.HexColor("#1f4e8c"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.8, spaceBefore=6,
                    spaceAfter=3, textColor=colors.HexColor("#1f4e8c"))
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.2, leading=10.5, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=8)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
TITLE = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19, leading=24,
                       textColor=colors.HexColor("#1f4e8c"))
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=10.5, leading=14)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.2, leading=10, alignment=0, spaceAfter=0)


def P(t):
    return Paragraph(t, BODY)


def B(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def fig(name, width_cm, caption):
    p = FIG / name
    if not p.is_file():
        return [P(f"<i>[figure manquante : {name}]</i>")]
    from PIL import Image as PI
    w, h = PI.open(p).size
    img = Image(str(p), width=width_cm * cm, height=width_cm * cm * h / w)
    return [KeepTogether([img, Paragraph(caption, CAP)])]


def table(data, widths, header=True):
    rows = [[Paragraph(str(c), CELL) for c in r] for r in data]
    t = Table(rows, colWidths=[w * cm for w in widths], hAlign="CENTER")
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f4"))]
    t.setStyle(TableStyle(st))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Conduite autonome par imitation — simulateur DonkeyCar")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


def build():
    s = []
    # ------------------------------------------------------------------ title + abstract
    s += [Spacer(1, 1.2 * cm), Paragraph("Conduite autonome multi-pistes par imitation", TITLE),
          Paragraph("Un réseau convolutif qui conduit à partir de la seule caméra dans le simulateur DonkeyCar : "
                    "données, entraînement distant, généralisation à des pistes jamais vues", SUB),
          Spacer(1, 0.5 * cm)]
    s += [Paragraph("Résumé", H2), P(
        "Nous entraînons un réseau de neurones convolutif (CNN) à conduire une voiture dans le simulateur DonkeyCar "
        "à partir de l'image de sa caméra et de sa vitesse, sans connaître sa position sur la piste. Le réseau "
        "imite un <b>enseignant</b> (un autopilote qui, lui, connaît la ligne centrale de la piste). Les données "
        "sont collectées sur le PC (simulation temps réel), l'entraînement est fait sur Kaggle. L'objectif est un "
        "modèle qui roule vite et proprement sur <b>toutes</b> les pistes, y compris des pistes <b>jamais vues</b> "
        "pendant l'entraînement. Le meilleur modèle obtenu (<b>cnn_multi_v1</b>) boucle sans sortie de piste trois "
        "circuits d'entraînement presque à la vitesse de l'enseignant (meilleur tour 3 à 10 % plus lent) et "
        "<b>généralise à deux circuits qu'il n'a jamais vus</b> (warren et mini_monaco, piste de test finale). "
        "Le rapport montre aussi ce qui n'a pas marché et pourquoi : ajouter des pistes très différentes, "
        "un réseau pré-entraîné et des augmentations fortes n'a pas suffi, et l'arrêt d'entraînement choisi sur "
        "une piste inconnue produit des modèles sous-entraînés. Une piste (mountain_track) reste hors de portée "
        "de tous les modèles ; nous en donnons la cause.")]
    s += [Spacer(1, 0.3 * cm), table([
        ["Élément", "Choix", "Justification courte"],
        ["Apprentissage", "Imitation (behavioural cloning) + DAgger",
         "Un enseignant parfait existe dans le simulateur ; DAgger corrige l'accumulation d'erreurs."],
        ["Entrées / sorties", "Image 64x160 + vitesse → direction, accélération, frein",
         "Aucune information privilégiée : le modèle est transférable à une vraie voiture."],
        ["Réseau", "DriveNet (PilotNet réduit, ~1 M paramètres)", "8 ms par image sur le CPU du PC : temps réel garanti."],
        ["Calcul", "Collecte sur PC, entraînement sur Kaggle",
         "Le PC (2 cœurs, 8 Go, sans GPU) ne peut pas entraîner sur 130 000 images."],
        ["Évaluation", "Conduite réelle dans le simulateur, 10 pistes",
         "L'erreur image par image ne prédit pas la qualité de conduite (section 5.2)."],
    ], [3.0, 6.0, 7.6])]
    s += [PageBreak()]

    # ------------------------------------------------------------------ 1 intro
    s += [Paragraph("1. Objectif et contraintes", H1), P(
        "La voiture doit parcourir une piste le plus vite possible sans en sortir, en n'utilisant que sa caméra "
        "frontale (320x240) et sa vitesse. Le simulateur fournit dix pistes de styles très différents (intérieur, "
        "parking, route de campagne, herbe, piste miniature, route de montagne...). Le but n'est pas de réussir "
        "une piste apprise par cœur mais d'obtenir un pilote qui <b>généralise</b> : c'est le critère principal."),
          P("Trois contraintes pratiques ont guidé tous les choix :")]
    s += B(["<b>Matériel</b> : PC à CPU i5-6300U (2 cœurs), 8 Go de RAM, sans GPU. La simulation tourne en "
            "temps réel sur ce PC et le réseau doit décider en quelques millisecondes pendant que le simulateur "
            "utilise le même processeur.",
            "<b>Simulateur Windows en temps réel</b> : il ne peut pas tourner sur un serveur de calcul. La collecte "
            "et l'évaluation se font donc sur le PC ; seul l'entraînement est déporté (Kaggle).",
            "<b>Temps</b> : chaque aller-retour (collecte, envoi de 3 à 4 Go, entraînement, test) prend plusieurs "
            "heures, ce qui limite le nombre d'expériences."])
    s += fig("pipeline.png", 16.5, "Figure 1 — Chaîne de travail. Le simulateur et l'évaluation restent sur le PC, "
             "l'entraînement est fait sur Kaggle ; la boucle DAgger ré-injecte les erreurs du modèle dans les données.")

    # ------------------------------------------------------------------ 2 data
    s += [Paragraph("2. Données", H1), Paragraph("2.1 Pistes et rôle de chaque piste", H2), P(
        "Les pistes sont réparties en trois groupes. Cette séparation est la base de toute mesure de "
        "généralisation : une piste utilisée pour choisir un modèle ne peut plus servir de test.")]
    s += B(["<b>Entraînement (8 pistes)</b> : roboracingleague_1, circuit_launch, generated_track, warehouse, "
            "warren, waveshare, sparkfun_avc, generated_road.",
            "<b>Validation (mountain_track)</b> : jamais apprise, sert à comparer les modèles entre eux.",
            "<b>Test final (mini_monaco)</b> : jamais apprise ni utilisée pour un choix ; mesurée une seule fois "
            "par modèle."])
    s += fig("tracks.png", 16.5, "Figure 2 — Image caméra de chaque piste. Les pointillés jaunes délimitent la "
             "bande conservée (lignes 80 à 215) : le ciel/décor du haut et le capot du bas sont retirés.")
    s += [Paragraph("2.2 Enseignant et collecte", H2), P(
        "L'enseignant est un autopilote de poursuite de trajectoire : il connaît la ligne centrale (nœuds de la "
        "piste), son écart latéral et son cap, et calcule direction, accélération et frein (vitesse cible réduite "
        "avant les virages). Ses réglages ont été optimisés piste par piste par une recherche automatique "
        "(meilleur tour sous contrainte d'écart maximal). Sur les pistes où il a un réglage il boucle sans sortie "
        "(une seule sortie en 2 min sur warehouse ; figure 4, ligne « Enseignant »)."),
          P("Deux types de données sont enregistrés (image, vitesse, commande de l'enseignant à chaque image) :")]
    s += B(["<b>Conduite bruitée</b> : l'enseignant conduit, on ajoute des perturbations à sa direction ; "
            "l'étiquette reste la commande <i>non bruitée</i>. Le modèle voit ainsi des situations de "
            "récupération (voiture décentrée) qu'une conduite parfaite ne montre jamais.",
            "<b>DAgger</b> : c'est le CNN qui conduit, l'enseignant indique pour chaque image la commande qu'il "
            "aurait donnée. On collecte exactement les situations où le modèle se trompe — c'est la réponse "
            "classique au problème d'accumulation d'erreurs du clonage de comportement."])
    s += [P("Total : 19 sessions, <b>132 000 images</b> (4 Go après prétraitement). Deux pistes (sparkfun_avc, "
            "generated_road) ne permettent pas à l'enseignant de faire un tour propre (obstacles en carton sur la "
            "ligne centrale ; route ouverte non bouclée) : elles sont enregistrées à vitesse modérée, car les "
            "étiquettes restent correctes même si l'enseignant sort parfois de la route.")]

    # ------------------------------------------------------------------ 3 model
    s += [Paragraph("3. Modèle et entraînement", H1), Paragraph("3.1 Prétraitement et réseau", H2), P(
        "L'image est recadrée (lignes 80 à 215) puis réduite à 64x160 ; la même fonction est utilisée à "
        "l'entraînement et en conduite, ce qui élimine tout écart entre les deux. Le réseau DriveNet est une "
        "version réduite de PilotNet (NVIDIA) : cinq convolutions avec BatchNorm, puis deux couches denses qui "
        "reçoivent aussi la vitesse (le freinage dépend de la vitesse). Trois sorties : direction (tanh), "
        "accélération (sigmoïde) et frein (régression). Sa taille (~1 M paramètres) est choisie pour décider en "
        "<b>8 ms</b> sur le CPU du PC, une marge suffisante à 20 images/s même avec deux réseaux en parallèle.")]
    s += fig("architecture.png", 16.5, "Figure 3 — DriveNet : 5 convolutions (BatchNorm + ReLU), la vitesse est "
             "concaténée avant les couches denses.")
    s += [Paragraph("3.2 Entraînement", H2), P(
        "Perte = erreur quadratique sur la direction + 0,5 x accélération + 0,1 x frein (pondéré car les images "
        "de freinage sont rares). Chaque piste a le même poids dans les tirages, sinon les pistes les plus "
        "enregistrées dominent. Augmentations « v1 » : miroir horizontal (avec direction inversée, ce qui "
        "équilibre virages à gauche et à droite), luminosité, contraste, dominante de couleur, saturation, "
        "bande d'ombre, bruit. Validation : les 15 % finaux de chaque session (coupe temporelle, pour ne pas "
        "valider sur des images quasi identiques à celles d'entraînement)."),
          P("Calcul : Kaggle n'a fourni <b>aucun GPU</b> pendant les dix dernières heures du projet (session restée "
            "en file d'attente). Les derniers entraînements ont donc été faits sur les CPU de Kaggle (8 min par "
            "époque pour DriveNet, 16 min pour ResNet18 sur une image sur deux), ce qui a limité les expériences.")]

    # ------------------------------------------------------------------ 4 protocol
    s += [Paragraph("4. Protocole d'évaluation", H1), P(
        "Un modèle est jugé sur sa <b>conduite</b>, pas sur son erreur hors ligne : sur chaque piste il conduit "
        "2 minutes depuis la ligne de départ ; une sortie de piste ou une collision remet la voiture au départ. "
        "On compte les <b>tours propres</b> (sans aucune sortie), les <b>sorties</b>, la vitesse moyenne et le "
        "meilleur tour. Une sortie est déclarée quand l'écart à la ligne centrale dépasse 3 m (bord de la "
        "route). Exception justifiée par les images : sur mountain_track la ligne de référence est la ligne jaune "
        "d'une route à deux voies, et à 3 m la voiture est encore dans la voie de gauche ; le bord y est à 4 m."),
          P("Le simulateur tournant parfois plus lentement que le temps réel (pistes lourdes à afficher), les "
            "limites de temps du réglage de l'enseignant sont exprimées en temps simulé et le nombre de sorties est "
            "aussi rapporté par minute simulée.")]

    # ------------------------------------------------------------------ 5 results
    s += [Paragraph("5. Expériences et résultats", H1), Paragraph("5.1 Modèles comparés", H2), table([
        ["Modèle", "Données", "Idée testée"],
        ["cnn_multi_v1", "3 pistes, conduite bruitée", "Base : DriveNet + augmentations v1"],
        ["cnn_all_v1", "5 pistes (+ warehouse, warren) + DAgger", "Plus de pistes = meilleure généralisation ?"],
        ["DriveNet aug. fortes", "6 pistes + DAgger", "Augmentations fortes (couleurs permutées, gris, zoom, "
         "rotation, textures, masquage) ; époque choisie sur mountain_track"],
        ["ResNet18 pré-entraîné", "6 pistes + DAgger (1 image sur 2)",
         "Début de ResNet18 appris sur ImageNet (bords, lignes génériques)"],
        ["Ensemble", "cnn_multi_v1 + cnn_all_v1", "Fusion : moyenne des commandes des deux réseaux"],
    ], [3.4, 5.2, 8.0])]
    s += [Spacer(1, 0.25 * cm)]
    s += fig("results.png", 17.0, "Figure 4 — Résultats en conduite (tours propres / sorties en 2 min). "
             "« – » : non mesuré (l'enseignant n'a pas de réglage pour les pistes de test ; mini_monaco n'est "
             "mesurée qu'une fois par modèle retenu).")
    s += [P("<b>Le meilleur compromis est cnn_multi_v1</b>. Sur ses trois pistes d'entraînement il ne sort jamais "
            "et roule à la vitesse de l'enseignant (meilleurs tours 15,95 / 14,9 / 9,1 s contre 15,5 / 14,4 / "
            "8,2 s, soit 3 à 10 % plus lent). Il <b>généralise</b> à deux circuits jamais vus : warren (6 tours "
            "propres, 3 sorties) et surtout <b>mini_monaco, la piste de test</b> (4 tours propres, 1 sortie, "
            "meilleur tour 20,6 s). cnn_all_v1, entraîné sur deux pistes de plus, réussit warehouse et warren mais "
            "perd circuit_launch et fait moins bien sur mini_monaco : ajouter des pistes très différentes sans "
            "augmenter la capacité ni la durée d'entraînement a dilué l'apprentissage.")]

    s += [Paragraph("5.2 Généralisation : ce que montrent les courbes", H2), P(
        "Pour viser la généralisation, nous avons suivi pendant l'entraînement l'erreur de direction sur "
        "mountain_track, jamais apprise. La figure 5 montre un résultat net et reproductible sur deux "
        "architectures : l'erreur sur les pistes d'entraînement baisse à chaque époque, mais l'erreur sur la "
        "piste inconnue atteint son minimum très tôt (époque 2 à 5) puis <b>remonte</b> : au-delà, le réseau "
        "apprend des détails propres aux pistes d'entraînement.")]
    s += fig("curves.png", 15.5, "Figure 5 — Erreur de direction (RMSE) par époque : validation des pistes "
             "d'entraînement (bleu) et piste jamais vue (rouge). Pointillé : époque retenue par le critère "
             "« piste inconnue ».")
    s += [P("Nous avons d'abord retenu l'époque qui minimise l'erreur sur la piste inconnue. <b>C'était une "
            "erreur</b>, et c'est l'enseignement principal du projet : ces modèles, arrêtés trop tôt, étaient "
            "sous-entraînés (erreur 0,19 à 0,25 sur les pistes d'entraînement contre 0,09 pour cnn_all_v1) et "
            "conduisent mal <b>partout</b>, y compris sur la piste inconnue (figure 4 : 0 tour propre sur "
            "mini_monaco). L'erreur image par image sur une piste différente n'est pas un bon indicateur de la "
            "conduite : la conduite est une boucle fermée où une petite erreur systématique s'accumule. Le "
            "critère a été corrigé (époque choisie sur la validation des pistes d'entraînement, comparaison des "
            "modèles par la conduite sur mountain_track) ; le pré-entraînement ImageNet et les augmentations "
            "fortes n'ont pas pu être ré-évalués avec ce critère faute de GPU.")]

    s += [Paragraph("5.3 Fusion de modèles", H2), P(
        "Deux fusions ont été étudiées. (1) La <b>moyenne des poids</b> (« model soup ») de plusieurs "
        "entraînements partant des mêmes poids initiaux : implémentée (choix gourmand des ingrédients) mais "
        "non exploitable ici, les entraînements nécessaires n'ayant pu tourner qu'en CPU. (2) "
        "L'<b>ensemble</b> : les deux réseaux conduisent en même temps et leurs commandes sont moyennées. "
        "DriveNet étant léger, l'ensemble tient en temps réel (environ 30 ms pour deux réseaux, contre 16 ms "
        "pour un seul sur le PC chargé). Sur circuit_launch, où cnn_all_v1 seul échoue (0 / 9), l'ensemble "
        "boucle 6 tours avec 1 sortie : la moyenne corrige les erreurs non corrélées des deux modèles. Il "
        "n'apporte en revanche rien sur mountain_track, où les deux modèles se trompent dans le même sens.")]

    s += [Paragraph("5.4 Analyse de l'échec sur mountain_track", H2), P(
        "Aucun modèle ne passe le premier virage à droite de mountain_track, même ralenti (accélération x 0,65). "
        "Les images montrent pourquoi : la route a deux voies séparées par une ligne jaune, et le modèle, "
        "habitué à des pistes où la bande à suivre est délimitée par ses bords, ne braque pas assez et dérive "
        "dans la voie de gauche jusqu'au rail ; un fort reflet du soleil masque aussi le marquage. Aucune piste "
        "d'entraînement n'a cette géométrie (generated_road, ajoutée en fin de projet, en est la plus proche). "
        "C'est un manque de données, pas un défaut de réglage.")]
    s += fig("mountain.png", 16.5, "Figure 6 — mountain_track vue par le modèle avant la sortie : la voiture "
             "dérive vers la gauche (écart à la ligne jaune en mètres) au lieu de suivre le virage à droite.")

    # ------------------------------------------------------------------ 6 limits / conclusion
    s += [Paragraph("6. Limites et perspectives", H1)]
    s += B(["<b>Pistes non maîtrisées</b> : mountain_track (validation), waveshare (piste miniature, tours de "
            "4 s), sparkfun_avc (obstacles) et generated_road (route ouverte). Elles demandent des données "
            "spécifiques — l'enseignant y fonctionne, les données des trois dernières sont déjà collectées.",
            "<b>Calcul</b> : sans GPU, un entraînement complet prend plusieurs heures. Avec un GPU, les "
            "entraînements CPU lancés en fin de projet (DriveNet sur 8 pistes jusqu'à convergence, "
            "ResNet18 pré-entraîné, plusieurs graines pour la moyenne des poids) et un round DAgger "
            "supplémentaire sont la suite directe ; le code est prêt.",
            "<b>Vitesse</b> : le modèle copie la vitesse de l'enseignant ; un enseignant plus rapide (réglé par "
            "piste) donnerait directement un modèle plus rapide."])
    s += [Paragraph("7. Conclusion", H1), P(
        "Nous avons construit une chaîne complète de conduite autonome par imitation adaptée à un PC modeste : "
        "collecte avec un enseignant et DAgger sur le PC, entraînement déporté sur Kaggle, évaluation en "
        "conduite réelle sur dix pistes avec une séparation stricte entre entraînement, validation et test. Le "
        "modèle retenu, <b>cnn_multi_v1</b> (8 ms par image), boucle sans erreur ses pistes d'entraînement à "
        "la vitesse de l'enseignant et <b>généralise à deux circuits jamais vus</b>, dont la piste de test. "
        "Les expériences montrent aussi que la généralisation se mesure en conduite et non par l'erreur image "
        "par image, et qu'elle dépend d'abord de la ressemblance entre pistes d'entraînement et pistes "
        "nouvelles : c'est la diversité ciblée des données, plus que la taille du réseau, qui reste le levier "
        "principal.")]
    s += [Spacer(1, 0.3 * cm), P("<font size=8>Code : github.com/soufiane-ech/DonkeyCar — scripts principaux : "
                                 "tools/collect_all.py (collecte), tools/pack_kaggle.py (données), "
                                 "kaggle/train_kaggle.py (entraînement), kaggle/soup.py (fusion), "
                                 "tools/eval_tracks.py (évaluation), donkey/cnn.py (réseau et pilote).</font>")]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                            bottomMargin=1.8 * cm, title="Conduite autonome multi-pistes par imitation")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("written", OUT)


if __name__ == "__main__":
    build()
