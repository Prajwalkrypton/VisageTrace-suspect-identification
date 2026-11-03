import { render, screen, waitFor } from "@testing-library/react"
import { describe, it, expect } from "vitest"
import App from "./App"

describe("App shell", () => {
  it("renders the sidebar navigation and Investigate view", async () => {
    render(<App />)
    await waitFor(() => {
      expect(screen.getAllByText("VisageTrace")[0]).toBeInTheDocument()
      expect(screen.getByRole("heading", { name: "Investigate" })).toBeInTheDocument()
    }, { timeout: 10000 })
    expect(screen.getByText("History")).toBeInTheDocument()
    expect(screen.getAllByText(/Gallery/i)[0]).toBeInTheDocument()
    expect(screen.getByText("Training")).toBeInTheDocument()
    expect(screen.getByText("Evaluation")).toBeInTheDocument()
    expect(screen.getByText("System")).toBeInTheDocument()
  }, 15000)
})
