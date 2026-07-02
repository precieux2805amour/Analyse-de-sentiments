<script setup lang="ts">
// Sidebar essentiellement visuelle (l'app est une page unique) : elle pose le
// cadre « SaaS » de la maquette. L'item actif est piloté par le parent.
defineProps<{ actif: string }>();
const emit = defineEmits<{ (e: "naviguer", id: string): void }>();

const sections = [
  {
    titre: "Analyse",
    items: [
      { id: "analyser", label: "Nouvelle analyse", icone: "✨" },
      { id: "resultats", label: "Résultats", icone: "📊" },
    ],
  },
  {
    titre: "Modèle",
    items: [
      { id: "explication", label: "Explicabilité", icone: "🔍" },
      { id: "moteurs", label: "Moteurs", icone: "⚙️" },
    ],
  },
];
</script>

<template>
  <aside
    class="flex w-64 shrink-0 flex-col border-r border-slate-200 bg-slate-50 px-4 py-5 dark:border-slate-800 dark:bg-slate-900"
  >
    <!-- Marque -->
    <div class="mb-6 flex items-center gap-2 px-2">
      <div
        class="grid h-9 w-9 place-items-center rounded-lg bg-accent-600 text-lg text-white"
      >
        💬
      </div>
      <div class="leading-tight">
        <p class="text-sm font-semibold text-slate-800 dark:text-slate-100">
          Sentiments FR
        </p>
        <p class="text-xs text-slate-500">Data Mining</p>
      </div>
    </div>

    <button
      @click="emit('naviguer', 'analyser')"
      class="mb-6 flex items-center justify-center gap-2 rounded-lg bg-accent-600 px-3 py-2 text-sm font-medium text-white shadow-sm hover:bg-accent-700"
    >
      <span>＋</span> Nouvelle analyse
    </button>

    <nav class="flex flex-col gap-5">
      <div v-for="s in sections" :key="s.titre">
        <p
          class="mb-1 px-2 text-xs font-medium uppercase tracking-wide text-slate-400"
        >
          {{ s.titre }}
        </p>
        <button
          v-for="it in s.items"
          :key="it.id"
          @click="emit('naviguer', it.id)"
          class="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-sm"
          :class="
            actif === it.id
              ? 'bg-accent-100 font-medium text-accent-700 dark:bg-slate-800 dark:text-accent-500'
              : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
          "
        >
          <span>{{ it.icone }}</span> {{ it.label }}
        </button>
      </div>
    </nav>

    <div class="mt-auto px-2 text-xs text-slate-400">
      Master IG/ID — ENEAM/UAC
    </div>
  </aside>
</template>
