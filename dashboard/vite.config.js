import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [react()],
  publicDir: path.resolve(__dirname, "../reports"),
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
 
  build: {
    outDir: "dist",
    sourcemap: true,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor:   ["react", "react-dom"],
          charts:   ["recharts"],
          icons:    ["lucide-react"],
        },
      },
    },
  },
});
