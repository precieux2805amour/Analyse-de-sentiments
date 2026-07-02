<script setup lang="ts">
import { ref, onMounted } from "vue";

const sombre = ref(false);

function appliquer() {
  document.documentElement.classList.toggle("dark", sombre.value);
  localStorage.setItem("theme", sombre.value ? "dark" : "light");
}

function basculer() {
  sombre.value = !sombre.value;
  appliquer();
}

onMounted(() => {
  const sauvegarde = localStorage.getItem("theme");
  sombre.value = sauvegarde
    ? sauvegarde === "dark"
    : window.matchMedia("(prefers-color-scheme: dark)").matches;
  appliquer();
});
</script>

<template>
  <button
    @click="basculer"
    class="grid h-9 w-9 place-items-center rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
    :title="sombre ? 'Passer en clair' : 'Passer en sombre'"
  >
    <span v-if="sombre">☀️</span>
    <span v-else>🌙</span>
  </button>
</template>
