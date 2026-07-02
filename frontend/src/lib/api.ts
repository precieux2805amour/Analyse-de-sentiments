// Client de l'API Python (FastAPI). Toutes les requêtes passent par /api/...
// En dev : proxy Vite vers http://127.0.0.1:8000 (voir vite.config.ts).
// En prod (Tauri) : VITE_API_BASE pointe vers le sidecar local.

const BASE = import.meta.env.VITE_API_BASE ?? "";

export interface Moteur {
  id: string;
  nom: string;
}

export interface ResultatTexte {
  texte: string;
  polarite: "positif" | "neutre" | "négatif";
  emoji: string;
  confiance: number;
  score_positif: number;
  mots_influents: [string, number][];
}

export interface Corpus {
  polarite_globale: string;
  emoji_global: string;
  score_moyen: number;
  distribution: Record<string, number>;
  resultats: ResultatTexte[];
}

export interface Sante {
  statut: string;
  moteurs: string[];
  camembert_pret: boolean;
  tfidf_disponible: boolean;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error((detail as any).detail || `Erreur ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  sante: () => fetch(`${BASE}/api/sante`).then((r) => json<Sante>(r)),

  moteurs: () => fetch(`${BASE}/api/moteurs`).then((r) => json<Moteur[]>(r)),

  analyser: (textes: string[] | string, moteur: string, zone?: [number, number]) =>
    fetch(`${BASE}/api/analyser`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ textes, moteur, zone_neutre: zone ?? null }),
    }).then((r) => json<Corpus>(r)),

  analyserFichier: (
    fichier: File,
    moteur: string,
    colonne?: string,
    zone?: [number, number],
  ) => {
    const fd = new FormData();
    fd.append("fichier", fichier);
    fd.append("moteur", moteur);
    if (colonne) fd.append("colonne", colonne);
    if (zone) {
      fd.append("zone_bas", String(zone[0]));
      fd.append("zone_haut", String(zone[1]));
    }
    return fetch(`${BASE}/api/analyser-fichier`, { method: "POST", body: fd }).then(
      (r) => json<Corpus | { besoin_colonne: true; colonnes: string[] }>(r),
    );
  },

  explication: (moteur: string, n = 15) =>
    fetch(`${BASE}/api/explication?moteur=${encodeURIComponent(moteur)}&n=${n}`).then(
      (r) => json<{ positifs: [string, number][]; negatifs: [string, number][] }>(r),
    ),
};
