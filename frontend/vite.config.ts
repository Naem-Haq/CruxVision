import {defineConfig} from 'vite'

// Keep the browser origin and Host together for FastAPI's WebSocket check.
// A local SSH forward can supply the backend on JJ's laptop.
export default defineConfig({
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {target: process.env.CRUX_API ?? 'http://127.0.0.1:8000', ws: true},
    },
  },
})
