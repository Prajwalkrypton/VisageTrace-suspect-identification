import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "./index.css"
import App from "./App"

async function prepareApp() {
  const isDev = import.meta.env.DEV
  const useMsw =
    import.meta.env.VITE_USE_MSW === "true" ||
    (!import.meta.env.VITE_API_BASE && isDev && import.meta.env.VITE_USE_MSW !== "false")

  if (useMsw) {
    const { worker } = await import("./mocks/browser")
    return worker.start({
      onUnhandledRequest: "bypass",
    })
  }
}

prepareApp().then(() => {
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
})
