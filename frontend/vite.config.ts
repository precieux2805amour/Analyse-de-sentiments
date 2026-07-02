import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import tailwindcss from "@tailwindcss/vite";

// Config Vite pour Tauri :
// - port fixe 5173 (Tauri pointe dessus en dev) ;
// - on n'efface pas les erreurs Rust dans la console.
export default defineConfig({
  plugins: [vue(), tailwindcss()],
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    // Proxy vers l'API Python en dev : le front appelle /api/... sans CORS.
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
