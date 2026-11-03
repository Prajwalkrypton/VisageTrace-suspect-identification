import { describe, it, expect } from "vitest"
import { render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { SystemPage } from "./SystemPage"

function renderWithClient(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  })
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>
  )
}

describe("SystemPage", () => {
  it("renders system diagnostics and health parameters from MSW", async () => {
    renderWithClient(<SystemPage />)

    expect(screen.getByText("System Status")).toBeInTheDocument()

    // Wait for health query to resolve
    await waitFor(() => {
      expect(screen.getByText(/ok/i)).toBeInTheDocument()
      expect(screen.getByText("Connected (pgvector)")).toBeInTheDocument()
    })

    expect(screen.getByText(/v0.1.0/i)).toBeInTheDocument()
    expect(screen.getByText("README.md")).toBeInTheDocument()
    expect(screen.getByText("INSTRUCTIONS.md")).toBeInTheDocument()
  })
})
