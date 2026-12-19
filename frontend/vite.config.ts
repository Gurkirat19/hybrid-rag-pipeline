import react from '@vitejs/plugin-react'
import path from 'node:path'
import { defineConfig } from 'vite'

// Adapted from nicoburniske/muse-frontend vite.config.ts (proxy retargeted
// from its GraphQL backend to this project's FastAPI service).
export default defineConfig({
   // Relative assets: served by FastAPI at / and openable as a file
   // (standalone simulation fallback) alike.
   base: './',
   resolve: { alias: { '@': path.resolve(__dirname, './src') } },
   server: {
      port: 5173,
      proxy: {
         '/query': 'http://localhost:8000',
         '/ingest': 'http://localhost:8000',
         '/documents': 'http://localhost:8000',
         '/evaluate': 'http://localhost:8000',
         '/health': 'http://localhost:8000',
      },
   },
   plugins: [react()],
})
