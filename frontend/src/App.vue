<script setup lang="ts">
import { ref, onMounted, computed } from "vue";
import Sidebar from "./components/Sidebar.vue";
import ThemeToggle from "./components/ThemeToggle.vue";
import DistributionBar from "./components/DistributionBar.vue";
import ResultsTable from "./components/ResultsTable.vue";
import { api, type Corpus, type Moteur } from "./lib/api";

// --- État ---------------------------------------------------------------
const moteurs = ref<Moteur[]>([]);
const moteurChoisi = ref<string>("");
const texte = ref("");
const ligneParLigne = ref(false);
const fichier = ref<File | null>(null);
const colonne = ref<string>("");
const colonnesDispo = ref<string[]>([]);
const zoneBas = ref(0.4);
const zoneHaut = ref(0.6);

const chargement = ref(false);
const erreur = ref("");
const corpus = ref<Corpus | null>(null);
const camembertPret = ref(false);
const navActif = ref("analyser");

const estTfidf = computed(() => moteurChoisi.value.startsWith("TF-IDF"));

// --- Cycle de vie -------------------------------------------------------
onMounted(async () => {
  try {
    const [liste, sante] = await Promise.all([api.moteurs(), api.sante()]);
    moteurs.value = liste;
    moteurChoisi.value = liste[0]?.id ?? "";
    camembertPret.value = sante.camembert_pret;
    if (!camembertPret.value) sonderCamembert();
  } catch (e: any) {
    erreur.value = "API injoignable : lancez le backend (uv run uvicorn api.serveur:app --port 8000).";
  }
});

// Sonde l'état de CamemBERT jusqu'à ce qu'il soit prêt.
function sonderCamembert() {
  const t = setInterval(async () => {
    try {
      const s = await api.sante();
      if (s.camembert_pret) {
        camembertPret.value = true;
        clearInterval(t);
      }
    } catch {
      clearInterval(t);
    }
  }, 3000);
}

// --- Actions ------------------------------------------------------------
function onFichier(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0] ?? null;
  fichier.value = f;
  colonnesDispo.value = [];
  colonne.value = "";
}

async function analyser() {
  erreur.value = "";
  corpus.value = null;
  chargement.value = true;
  const zone: [number, number] = [zoneBas.value, zoneHaut.value];
  try {
    let res;
    if (fichier.value) {
      res = await api.analyserFichier(
        fichier.value,
        moteurChoisi.value,
        colonne.value || undefined,
        zone,
      );
      if ("besoin_colonne" in res) {
        colonnesDispo.value = res.colonnes;
        colonne.value = res.colonnes[0] ?? "";
        chargement.value = false;
        return; // on attend que l'utilisateur choisisse la colonne
      }
    } else {
      const entree = ligneParLigne.value
        ? texte.value.split("\n").map((l) => l.trim()).filter(Boolean)
        : texte.value;
      res = await api.analyser(entree, moteurChoisi.value, zone);
    }
    corpus.value = res as Corpus;
    navActif.value = "resultats";
  } catch (e: any) {
    erreur.value = e.message ?? "Erreur d'analyse.";
  } finally {
    chargement.value = false;
  }
}

function exporterCsv() {
  if (!corpus.value) return;
  const lignes = [["texte", "polarite", "confiance", "score_positif"]];
  for (const r of corpus.value.resultats)
    lignes.push([r.texte, r.polarite, r.confiance.toFixed(4), r.score_positif.toFixed(4)]);
  const csv = lignes.map((l) => l.map((c) => `"${c.replace(/"/g, '""')}"`).join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "resultats_sentiments.csv";
  a.click();
  URL.revokeObjectURL(url);
}
</script>

<template>
  <div class="flex h-screen bg-white text-slate-800 dark:bg-slate-950 dark:text-slate-100">
    <Sidebar :actif="navActif" @naviguer="navActif = $event" />

    <!-- Zone principale -->
    <main class="flex flex-1 flex-col overflow-hidden">
      <!-- Barre supérieure -->
      <header
        class="flex items-center justify-between border-b border-slate-200 px-8 py-4 dark:border-slate-800"
      >
        <div>
          <h1 class="text-lg font-semibold">Analyse de sentiments</h1>
          <p class="text-xs text-slate-500">Français · lexique, TF-IDF & CamemBERT</p>
        </div>
        <div class="flex items-center gap-3">
          <span
            class="flex items-center gap-1.5 rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-500 dark:bg-slate-800"
          >
            <span
              class="h-2 w-2 rounded-full"
              :class="camembertPret ? 'bg-accent-500' : 'bg-amber-400'"
            />
            CamemBERT {{ camembertPret ? "prêt" : "chargement…" }}
          </span>
          <ThemeToggle />
        </div>
      </header>

      <!-- Contenu défilant -->
      <div class="flex-1 overflow-y-auto px-8 py-8">
        <div class="mx-auto max-w-3xl space-y-8">
          <!-- Carte centrale de saisie -->
          <section class="text-center">
            <div
              class="mx-auto mb-4 grid h-12 w-12 place-items-center rounded-xl bg-accent-600 text-2xl text-white"
            >
              💬
            </div>
            <h2 class="mb-6 text-2xl font-bold">Que voulez-vous analyser&nbsp;?</h2>

            <div
              class="rounded-2xl border border-slate-200 bg-white p-4 text-left shadow-sm dark:border-slate-700 dark:bg-slate-900"
            >
              <textarea
                v-model="texte"
                rows="4"
                :disabled="!!fichier"
                placeholder="Saisissez un texte… ex. : Ce film était magnifique, un vrai bonheur !"
                class="w-full resize-none bg-transparent text-sm outline-none placeholder:text-slate-400 disabled:opacity-50"
              />

              <div class="mt-3 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3 dark:border-slate-800">
                <!-- Moteur -->
                <select
                  v-model="moteurChoisi"
                  class="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
                >
                  <option v-for="m in moteurs" :key="m.id" :value="m.id">{{ m.nom }}</option>
                </select>

                <!-- Fichier -->
                <label
                  class="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  📎 {{ fichier ? fichier.name : "Fichier (.txt/.csv/.json)" }}
                  <input type="file" accept=".txt,.csv,.json,.jsonl" class="hidden" @change="onFichier" />
                </label>
                <button
                  v-if="fichier"
                  @click="fichier = null; colonnesDispo = []"
                  class="text-xs text-slate-400 hover:text-negatif"
                >
                  ✕ retirer
                </button>

                <label class="flex items-center gap-1.5 text-xs text-slate-500" v-if="!fichier">
                  <input type="checkbox" v-model="ligneParLigne" /> ligne par ligne
                </label>

                <button
                  @click="analyser"
                  :disabled="chargement"
                  class="ml-auto flex items-center gap-2 rounded-lg bg-accent-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-700 disabled:opacity-60"
                >
                  <span v-if="chargement" class="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                  {{ chargement ? "Analyse…" : "Analyser" }}
                </button>
              </div>

              <!-- Choix de colonne (CSV/JSON) -->
              <div v-if="colonnesDispo.length" class="mt-3 flex items-center gap-2 text-xs">
                <span class="text-slate-500">Colonne à analyser :</span>
                <select v-model="colonne" class="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800">
                  <option v-for="c in colonnesDispo" :key="c" :value="c">{{ c }}</option>
                </select>
                <button @click="analyser" class="rounded-lg bg-accent-600 px-3 py-1 font-medium text-white">Valider</button>
              </div>

              <!-- Zone neutre (TF-IDF / CamemBERT) -->
              <div v-if="!moteurChoisi.startsWith('Lexique')" class="mt-3 flex items-center gap-3 text-xs text-slate-500">
                <span>Zone neutre : {{ zoneBas.toFixed(2) }} – {{ zoneHaut.toFixed(2) }}</span>
                <input type="range" min="0" max="0.5" step="0.05" v-model.number="zoneBas" class="accent-accent-600" />
                <input type="range" min="0.5" max="1" step="0.05" v-model.number="zoneHaut" class="accent-accent-600" />
              </div>
            </div>

            <p v-if="erreur" class="mt-3 text-sm text-negatif">{{ erreur }}</p>
          </section>

          <!-- Résultats -->
          <section v-if="corpus" class="space-y-6">
            <!-- Synthèse -->
            <div class="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-700 dark:bg-slate-900">
              <div class="mb-4 flex items-center justify-between">
                <div class="flex items-center gap-3">
                  <span class="text-3xl">{{ corpus.emoji_global }}</span>
                  <div>
                    <p class="text-xs uppercase tracking-wide text-slate-400">Polarité globale</p>
                    <p class="text-xl font-bold capitalize">{{ corpus.polarite_globale }}</p>
                  </div>
                </div>
                <div class="text-right">
                  <p class="text-xs uppercase tracking-wide text-slate-400">Score moyen P(+)</p>
                  <p class="text-xl font-bold tabular-nums">{{ corpus.score_moyen.toFixed(2) }}</p>
                </div>
              </div>
              <DistributionBar :distribution="corpus.distribution" />
            </div>

            <!-- Tableau détaillé -->
            <div>
              <div class="mb-3 flex items-center justify-between">
                <h3 class="font-semibold">Détail ({{ corpus.resultats.length }} texte{{ corpus.resultats.length > 1 ? 's' : '' }})</h3>
                <button @click="exporterCsv" class="rounded-lg border border-slate-200 px-3 py-1.5 text-xs hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">
                  ⬇ Exporter CSV
                </button>
              </div>
              <ResultsTable :resultats="corpus.resultats" />
            </div>

            <!-- Mots influents (phrase unique) -->
            <div
              v-if="corpus.resultats.length === 1 && corpus.resultats[0].mots_influents.length"
              class="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-700 dark:bg-slate-900"
            >
              <h3 class="mb-3 font-semibold">Mots les plus influents</h3>
              <div class="flex flex-wrap gap-2">
                <span
                  v-for="([mot, poids], i) in corpus.resultats[0].mots_influents"
                  :key="i"
                  class="rounded-full px-2.5 py-1 text-xs font-medium"
                  :style="{
                    backgroundColor: poids >= 0 ? 'var(--color-accent-100)' : '#fee2e2',
                    color: poids >= 0 ? 'var(--color-accent-700)' : '#b91c1c',
                  }"
                >
                  {{ mot }}
                </span>
              </div>
              <p class="mt-2 text-xs text-slate-400">Vert = pousse vers positif · Rouge = vers négatif</p>
            </div>
          </section>
        </div>
      </div>
    </main>
  </div>
</template>
