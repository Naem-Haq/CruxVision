import {defineConfig} from 'vite'

// The dev server forwards API and WebSocket traffic to FastAPI, which may be
// local or reached through an SSH tunnel (ssh -N -L 8000:127.0.0.1:8000 ...).
// Override with CRUX_API=http://host:port npm run dev.
const target = process.env.CRUX_API ?? 'http://127.0.0.1:8000'

export default defineConfig({
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target,
        ws: true,
        // FastAPI only trusts its own Host header and rejects WebSocket
        // handshakes whose Origin differs from that host, so present the
        // proxied request as same-origin.
        changeOrigin: true,
        configure: proxy => {
          proxy.on('proxyReqWs', request => request.setHeader('origin', target))
        },
      },
    },
  },
})
