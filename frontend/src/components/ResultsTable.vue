<script setup lang="ts">
import type { ResultatTexte } from "../lib/api";

defineProps<{ resultats: ResultatTexte[] }>();

const classe: Record<string, string> = {
  positif: "text-[color:var(--color-positif)]",
  neutre: "text-[color:var(--color-neutre)]",
  négatif: "text-[color:var(--color-negatif)]",
};
</script>

<template>
  <div
    class="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700"
  >
    <table class="w-full text-sm">
      <thead
        class="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500 dark:bg-slate-800 dark:text-slate-400"
      >
        <tr>
          <th class="px-4 py-3 font-medium">Texte</th>
          <th class="px-4 py-3 font-medium">Sentiment</th>
          <th class="px-4 py-3 font-medium text-right">Confiance</th>
          <th class="px-4 py-3 font-medium text-right">Score P(+)</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-slate-100 dark:divide-slate-800">
        <tr
          v-for="(r, i) in resultats"
          :key="i"
          class="hover:bg-slate-50 dark:hover:bg-slate-800/50"
        >
          <td class="max-w-md px-4 py-3 text-slate-700 dark:text-slate-200">
            <span class="line-clamp-2">{{ r.texte }}</span>
          </td>
          <td class="px-4 py-3 whitespace-nowrap">
            <span class="mr-1.5 text-base">{{ r.emoji }}</span>
            <span :class="['font-medium capitalize', classe[r.polarite]]">{{
              r.polarite
            }}</span>
          </td>
          <td class="px-4 py-3 text-right tabular-nums text-slate-600 dark:text-slate-300">
            <div class="flex items-center justify-end gap-2">
              <div class="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-700">
                <div
                  class="h-full rounded-full bg-accent-500"
                  :style="{ width: r.confiance * 100 + '%' }"
                />
              </div>
              {{ (r.confiance * 100).toFixed(0) }}%
            </div>
          </td>
          <td class="px-4 py-3 text-right tabular-nums text-slate-600 dark:text-slate-300">
            {{ r.score_positif.toFixed(2) }}
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
