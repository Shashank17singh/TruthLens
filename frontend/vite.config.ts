/// <reference types="vitest" />
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [
    react(),
    {
      name: 'react-scan',
      apply: 'serve',
      transformIndexHtml() {
        return [{
          tag: 'script',
          attrs: {
            src: 'https://cdn.jsdelivr.net/npm/react-scan@0.5.7/dist/auto.global.js',
            integrity: 'sha384-DDZCsimcjpG92OUulxf7DHi4rGS/fNIW7lC5DT8+5ftaTDiUKfzIq+pDTUbPjC86',
            crossorigin: 'anonymous',
          },
          injectTo: 'head-prepend',
        }]
      },
    },
  ],
  server: {
    port: 3000,
    proxy: {
      '/api/v1': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
      },
    },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
  },
})
