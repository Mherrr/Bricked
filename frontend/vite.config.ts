import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const server = process.env.BRICKED_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  build: { target: "es2022", chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": { target: server, changeOrigin: false } } },
});
