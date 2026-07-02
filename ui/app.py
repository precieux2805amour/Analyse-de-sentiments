"""
app.py — Interface graphique Flet (couches Analyse + Restitution).

Repères Flet pour un développeur web (Vue/Nuxt) :
  - `ft.Page` ≈ le document racine ; `page.add(...)` monte des contrôles.
  - Un *contrôle* (ft.Text, ft.Dropdown, …) ≈ un composant. On modifie ses
    propriétés en Python puis on appelle `.update()` (ou `page.update()`) pour
    re-render — il n'y a pas de réactivité automatique comme dans Vue.
  - Les handlers reçoivent un événement `e` (`e.control` = le contrôle source).
  - Le travail long (chargement modèle, analyse d'un gros corpus) tourne dans un
    THREAD pour ne pas geler l'UI ; on rafraîchit ensuite via `page.update()`.

Lancement :  uv run main.py   (ou : uv run flet run ui/app.py)
"""

from __future__ import annotations

import os
import threading

import flet as ft

from ingestion import (
    colonnes_disponibles,
    lire_fichier_texte,
    lire_saisie,
    lire_tabulaire,
)
from moteurs import MoteurCamembert, MoteurLexique, MoteurTfidf
from moteurs.base import NEGATIF, NEUTRE, POSITIF, ResultatAnalyse, ResultatCorpus
from moteurs.tfidf import CHEMIN_MODELE_DEFAUT
from pretraitement import nettoyer
from ui.visualisations import COULEURS, nuage_mots_base64, segments_surlignes

# Identifiants de source utilisés par le menu déroulant.
SRC_PHRASE = "phrase"
SRC_FICHIER = "fichier"
SRC_TABULAIRE = "tabulaire"


class ApplicationSentiments:
    """Encapsule l'état et les contrôles de l'application."""

    def __init__(self, page: ft.Page):
        self.page = page
        self.dernier_corpus: ResultatCorpus | None = None
        self.chemin_fichier: str | None = None

        # --- Moteurs (instanciés paresseusement) ---------------------- #
        self.moteurs: dict[str, object] = {}
        self.lexique = MoteurLexique()
        self.moteurs[self.lexique.nom] = self.lexique

        # TF-IDF seulement si le modèle a été entraîné.
        self.tfidf = None
        if os.path.exists(CHEMIN_MODELE_DEFAUT):
            self.tfidf = MoteurTfidf()
            self.moteurs[self.tfidf.nom] = self.tfidf

        # DistilCamemBERT : préchargé en arrière-plan dès le démarrage.
        self.camembert = MoteurCamembert()
        self.moteurs[self.camembert.nom] = self.camembert

        self._construire_ui()
        self._precharger_camembert()

    # ================================================================== #
    # Construction de l'interface                                        #
    # ================================================================== #
    def _construire_ui(self):
        page = self.page
        page.title = "Analyse de sentiments — français"
        page.theme_mode = ft.ThemeMode.LIGHT
        page.padding = 0

        # --- Sélecteur de source -------------------------------------- #
        self.dd_source = ft.Dropdown(
            label="Source",
            value=SRC_PHRASE,
            options=[
                ft.dropdown.Option(SRC_PHRASE, "Phrase / texte saisi"),
                ft.dropdown.Option(SRC_FICHIER, "Fichier texte (.txt)"),
                ft.dropdown.Option(SRC_TABULAIRE, "CSV / JSON (réseaux sociaux)"),
            ],
            on_change=self._on_source_change,
        )

        # Saisie libre (source = phrase)
        self.tf_saisie = ft.TextField(
            label="Texte à analyser",
            multiline=True,
            min_lines=4,
            max_lines=10,
            hint_text="Ex. : Ce film était magnifique, je ne m'attendais pas à ça !",
        )
        self.cb_par_ligne = ft.Checkbox(label="Analyser ligne par ligne", value=False)

        # Sélection de fichier (sources fichier / tabulaire)
        self.file_picker = ft.FilePicker(on_result=self._on_fichier_choisi)
        page.overlay.append(self.file_picker)  # un FilePicker vit dans l'overlay
        self.btn_fichier = ft.OutlinedButton(
            "Choisir un fichier", on_click=self._ouvrir_file_picker
        )
        self.txt_fichier = ft.Text("", italic=True, size=12)
        self.dd_colonne = ft.Dropdown(label="Colonne à analyser", visible=False)

        self.zone_fichier = ft.Column(
            [self.btn_fichier, self.txt_fichier, self.dd_colonne], visible=False
        )

        # --- Sélecteur de moteur (pattern Strategy côté UI) ----------- #
        self.dd_moteur = ft.Dropdown(
            label="Moteur d'analyse",
            value=next(iter(self.moteurs)),
            options=[ft.dropdown.Option(nom) for nom in self.moteurs],
            on_change=lambda e: self.page.update(),
        )

        # --- Curseur de zone neutre (seuillage) ----------------------- #
        self.zone_neutre = ft.RangeSlider(
            min=0.0,
            max=1.0,
            start_value=0.40,
            end_value=0.60,
            divisions=20,
            label="{value}",
            on_change=self._on_zone_change,
        )
        self.txt_zone = ft.Text("Zone neutre : 0.40 – 0.60", size=12)

        # --- Bouton analyser + indicateur ----------------------------- #
        self.btn_analyser = ft.FilledButton("Analyser", on_click=self._lancer_analyse)
        self.spinner = ft.ProgressRing(visible=False, width=18, height=18)
        self.txt_statut = ft.Text("", size=12)
        self.txt_camembert = ft.Text(
            "DistilCamemBERT : chargement en arrière-plan…", size=11, italic=True
        )

        panneau_gauche = ft.Container(
            width=380,
            padding=20,
            bgcolor="#f8fafc",
            content=ft.Column(
                [
                    ft.Text("Paramètres", size=20, weight=ft.FontWeight.BOLD),
                    self.dd_source,
                    self.tf_saisie,
                    self.cb_par_ligne,
                    self.zone_fichier,
                    ft.Divider(),
                    self.dd_moteur,
                    self.txt_zone,
                    self.zone_neutre,
                    ft.Row([self.btn_analyser, self.spinner]),
                    self.txt_statut,
                    ft.Divider(),
                    self.txt_camembert,
                ],
                spacing=12,
                scroll=ft.ScrollMode.AUTO,
            ),
        )

        # --- Panneau résultats ---------------------------------------- #
        self.zone_resultats = ft.Column(
            [ft.Text("Les résultats s'afficheront ici.", italic=True)],
            spacing=18,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )
        panneau_droit = ft.Container(
            expand=True, padding=24, content=self.zone_resultats
        )

        page.add(
            ft.Row([panneau_gauche, panneau_droit], expand=True, spacing=0)
        )

    # ================================================================== #
    # Préchargement DistilCamemBERT                                      #
    # ================================================================== #
    def _precharger_camembert(self):
        def tache():
            try:
                self.camembert.precharger()
                self.txt_camembert.value = "DistilCamemBERT : prêt ✓"
            except Exception as exc:  # noqa: BLE001 — on remonte l'erreur à l'UI
                self.txt_camembert.value = f"DistilCamemBERT indisponible : {exc}"
            self.txt_camembert.update()

        threading.Thread(target=tache, daemon=True).start()

    # ================================================================== #
    # Handlers                                                           #
    # ================================================================== #
    def _on_source_change(self, e):
        src = self.dd_source.value
        self.tf_saisie.visible = src == SRC_PHRASE
        self.cb_par_ligne.visible = src == SRC_PHRASE
        self.zone_fichier.visible = src in (SRC_FICHIER, SRC_TABULAIRE)
        self.dd_colonne.visible = False
        self.txt_fichier.value = ""
        self.chemin_fichier = None
        self.page.update()

    def _on_zone_change(self, e):
        bas, haut = self.zone_neutre.start_value, self.zone_neutre.end_value
        self.txt_zone.value = f"Zone neutre : {bas:.2f} – {haut:.2f}"
        self.txt_zone.update()

    def _ouvrir_file_picker(self, e):
        if self.dd_source.value == SRC_TABULAIRE:
            self.file_picker.pick_files(allowed_extensions=["csv", "json", "jsonl"])
        else:
            self.file_picker.pick_files(allowed_extensions=["txt"])

    def _on_fichier_choisi(self, e: ft.FilePickerResultEvent):
        if not e.files:
            return
        self.chemin_fichier = e.files[0].path
        self.txt_fichier.value = os.path.basename(self.chemin_fichier)
        # Pour un tabulaire, on propose les colonnes détectées.
        if self.dd_source.value == SRC_TABULAIRE:
            try:
                cols = colonnes_disponibles(self.chemin_fichier)
                self.dd_colonne.options = [ft.dropdown.Option(c) for c in cols]
                self.dd_colonne.value = cols[0] if cols else None
                self.dd_colonne.visible = True
            except Exception as exc:  # noqa: BLE001
                self._statut(f"Erreur lecture colonnes : {exc}", erreur=True)
        self.page.update()

    # ================================================================== #
    # Analyse (dans un thread)                                           #
    # ================================================================== #
    def _lancer_analyse(self, e):
        self.spinner.visible = True
        self.btn_analyser.disabled = True
        self._statut("Analyse en cours…")
        self.page.update()
        threading.Thread(target=self._analyser, daemon=True).start()

    def _analyser(self):
        try:
            textes = self._collecter_textes()
            textes = [nettoyer(t) for t in textes]  # prétraitement commun

            moteur = self.moteurs[self.dd_moteur.value]
            # Applique la zone neutre courante aux moteurs qui l'exploitent.
            if hasattr(moteur, "zone_neutre"):
                moteur.zone_neutre = (
                    self.zone_neutre.start_value,
                    self.zone_neutre.end_value,
                )

            resultat = moteur.analyser(textes)
            self.dernier_corpus = (
                resultat
                if isinstance(resultat, ResultatCorpus)
                else _corpus_singleton(resultat)
            )
            self._afficher_resultats(self.dernier_corpus, moteur)
            self._statut(f"{len(self.dernier_corpus.resultats)} texte(s) analysé(s).")
        except Exception as exc:  # noqa: BLE001
            self._statut(str(exc), erreur=True)
        finally:
            self.spinner.visible = False
            self.btn_analyser.disabled = False
            self.page.update()

    def _collecter_textes(self) -> list[str]:
        src = self.dd_source.value
        if src == SRC_PHRASE:
            return lire_saisie(self.tf_saisie.value or "", par_ligne=self.cb_par_ligne.value)
        if not self.chemin_fichier:
            raise ValueError("Aucun fichier sélectionné.")
        if src == SRC_FICHIER:
            return lire_fichier_texte(self.chemin_fichier)
        if not self.dd_colonne.value:
            raise ValueError("Choisissez la colonne à analyser.")
        return lire_tabulaire(self.chemin_fichier, self.dd_colonne.value)

    # ================================================================== #
    # Restitution                                                        #
    # ================================================================== #
    def _afficher_resultats(self, corpus: ResultatCorpus, moteur):
        blocs = [
            self._carte_synthese(corpus),
            self._carte_distribution(corpus),
        ]

        # Surlignage d'explicabilité si une seule phrase et moteur TF-IDF.
        if len(corpus.resultats) == 1 and corpus.resultats[0].mots_influents:
            blocs.append(self._carte_surlignage(corpus.resultats[0]))

        # Top mots du modèle (explicabilité globale, TF-IDF seulement).
        if isinstance(moteur, MoteurTfidf):
            blocs.append(self._carte_mots_modele(moteur))

        # Nuage de mots du corpus.
        img64 = nuage_mots_base64([r.texte for r in corpus.resultats])
        if img64:
            blocs.append(self._carte(ft.Text("Nuage de mots", weight=ft.FontWeight.BOLD),
                                     ft.Image(src_base64=img64, fit=ft.ImageFit.CONTAIN)))

        blocs.append(self._carte_tableau(corpus))
        blocs.append(
            ft.FilledButton("Exporter en CSV", on_click=self._exporter_csv)
        )

        self.zone_resultats.controls = blocs
        self.page.update()

    def _carte(self, *controls) -> ft.Card:
        return ft.Card(
            content=ft.Container(
                padding=16, content=ft.Column(list(controls), spacing=10)
            )
        )

    def _carte_synthese(self, corpus: ResultatCorpus) -> ft.Card:
        return self._carte(
            ft.Text("Synthèse", size=18, weight=ft.FontWeight.BOLD),
            ft.Row(
                [
                    _pastille(corpus.polarite_globale),
                    ft.Text(
                        f"Polarité globale : {corpus.polarite_globale}",
                        size=16,
                        weight=ft.FontWeight.BOLD,
                    ),
                ]
            ),
            ft.Text(f"Score moyen P(positif) : {corpus.score_moyen:.2f}"),
        )

    def _carte_distribution(self, corpus: ResultatCorpus) -> ft.Card:
        sections = []
        for polarite, part in corpus.distribution.items():
            if part <= 0:
                continue
            sections.append(
                ft.PieChartSection(
                    value=part * 100,
                    title=f"{part * 100:.0f}%",
                    color=COULEURS[polarite],
                    radius=90,
                    title_style=ft.TextStyle(color="white", weight=ft.FontWeight.BOLD),
                )
            )
        legende = ft.Row(
            [
                ft.Row([_pastille(p), ft.Text(p)], spacing=4)
                for p in (POSITIF, NEUTRE, NEGATIF)
            ],
            spacing=16,
        )
        return self._carte(
            ft.Text("Distribution des polarités", weight=ft.FontWeight.BOLD),
            ft.PieChart(sections=sections, height=240, expand=False),
            legende,
        )

    def _carte_surlignage(self, res: ResultatAnalyse) -> ft.Card:
        spans = [
            ft.TextSpan(
                f"{mot} ",
                style=ft.TextStyle(color=couleur, weight=ft.FontWeight.BOLD),
            )
            for mot, couleur in segments_surlignes(res.mots_influents)
        ]
        return self._carte(
            ft.Text("Mots les plus influents (cette phrase)", weight=ft.FontWeight.BOLD),
            ft.Text(spans=spans),
            ft.Text("Vert = pousse vers positif · Rouge = vers négatif", size=11, italic=True),
        )

    def _carte_mots_modele(self, moteur: MoteurTfidf) -> ft.Card:
        positifs, negatifs = moteur.mots_influents_globaux(n=15)
        col_pos = ft.Column(
            [ft.Text("Top mots positifs", weight=ft.FontWeight.BOLD, color=COULEURS[POSITIF])]
            + [ft.Text(f"{m}  ({c:+.2f})") for m, c in positifs]
        )
        col_neg = ft.Column(
            [ft.Text("Top mots négatifs", weight=ft.FontWeight.BOLD, color=COULEURS[NEGATIF])]
            + [ft.Text(f"{m}  ({c:+.2f})") for m, c in negatifs]
        )
        return self._carte(
            ft.Text("Explicabilité du modèle (coefficients LogReg)", weight=ft.FontWeight.BOLD),
            ft.Row([col_pos, col_neg], spacing=40, vertical_alignment=ft.CrossAxisAlignment.START),
        )

    def _carte_tableau(self, corpus: ResultatCorpus) -> ft.Card:
        lignes = []
        for r in corpus.resultats[:200]:  # plafond d'affichage pour rester fluide
            apercu = (r.texte[:90] + "…") if len(r.texte) > 90 else r.texte
            lignes.append(
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(apercu)),
                        ft.DataCell(ft.Row([_pastille(r.polarite), ft.Text(r.polarite)], spacing=4)),
                        ft.DataCell(ft.Text(f"{r.confiance:.2f}")),
                        ft.DataCell(ft.Text(f"{r.score_positif:.2f}")),
                    ]
                )
            )
        tableau = ft.DataTable(
            columns=[
                ft.DataColumn(ft.Text("Texte")),
                ft.DataColumn(ft.Text("Polarité")),
                ft.DataColumn(ft.Text("Confiance")),
                ft.DataColumn(ft.Text("P(positif)")),
            ],
            rows=lignes,
        )
        note = ""
        if len(corpus.resultats) > 200:
            note = f" (200 premiers sur {len(corpus.resultats)})"
        return self._carte(
            ft.Text(f"Détail par texte{note}", weight=ft.FontWeight.BOLD),
            ft.Column([tableau], scroll=ft.ScrollMode.AUTO),
        )

    # ================================================================== #
    # Export                                                             #
    # ================================================================== #
    def _exporter_csv(self, e):
        if not self.dernier_corpus:
            return
        self._save_picker = ft.FilePicker(on_result=self._ecrire_csv)
        self.page.overlay.append(self._save_picker)
        self.page.update()
        self._save_picker.save_file(
            file_name="resultats_sentiments.csv", allowed_extensions=["csv"]
        )

    def _ecrire_csv(self, e: ft.FilePickerResultEvent):
        if not e.path or not self.dernier_corpus:
            return
        import csv

        with open(e.path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["texte", "polarite", "confiance", "score_positif"])
            for r in self.dernier_corpus.resultats:
                w.writerow([r.texte, r.polarite, f"{r.confiance:.4f}", f"{r.score_positif:.4f}"])
        self._statut(f"Export écrit : {e.path}")

    # ================================================================== #
    # Utilitaires UI                                                     #
    # ================================================================== #
    def _statut(self, message: str, erreur: bool = False):
        self.txt_statut.value = message
        self.txt_statut.color = "#ef4444" if erreur else "#475569"
        self.txt_statut.update()


def _pastille(polarite: str) -> ft.Container:
    """Petite pastille de couleur associée à une polarité."""
    return ft.Container(width=14, height=14, bgcolor=COULEURS[polarite], border_radius=7)


def _corpus_singleton(res: ResultatAnalyse) -> ResultatCorpus:
    """Enveloppe un ResultatAnalyse unique en ResultatCorpus pour l'affichage."""
    from moteurs.base import agreger

    return agreger([res])


def main(page: ft.Page):
    ApplicationSentiments(page)


def lancer():
    """Point d'entrée appelé par main.py.

    Par défaut : mode navigateur (robuste, aucune dépendance système — utile
    sous Linux où le client desktop Flutter réclame libmpv.so.1).
    Pour forcer la fenêtre native : exporter FLET_VIEW=desktop avant de lancer
    (suppose libmpv.so.1 disponible sur le système).
    """
    if os.environ.get("FLET_VIEW", "web").lower() == "desktop":
        ft.app(target=main)
    else:
        ft.app(target=main, view=ft.AppView.WEB_BROWSER)


if __name__ == "__main__":
    lancer()
