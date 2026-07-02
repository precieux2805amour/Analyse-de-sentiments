<script setup lang="ts">
const props = defineProps<{ distribution: Record<string, number> }>();

const couleurs: Record<string, string> = {
  positif: "var(--color-positif)",
  neutre: "var(--color-neutre)",
  négatif: "var(--color-negatif)",
};

const ordre = ["positif", "neutre", "négatif"];
const parts = () =>
  ordre
    .filter((k) => (props.distribution[k] ?? 0) > 0)
    .map((k) => ({ cle: k, val: props.distribution[k], couleur: couleurs[k] }));
</script>

<template>
  <div>
    <div class="flex h-3 w-full overflow-hidden rounded-full">
      <div
        v-for="p in parts()"
        :key="p.cle"
        :style="{ width: p.val * 100 + '%', backgroundColor: p.couleur }"
        :title="`${p.cle} : ${(p.val * 100).toFixed(0)}%`"
      />
    </div>
    <div class="mt-2 flex flex-wrap gap-4 text-xs text-slate-600 dark:text-slate-300">
      <span v-for="p in parts()" :key="p.cle" class="flex items-center gap-1.5">
        <span
          class="inline-block h-2.5 w-2.5 rounded-full"
          :style="{ backgroundColor: p.couleur }"
        />
        {{ p.cle }} {{ (p.val * 100).toFixed(0) }}%
      </span>
    </div>
  </div>
</template>
