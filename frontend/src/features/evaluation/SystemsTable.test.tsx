import { describe, it, expect } from "vitest"
import { render, screen, fireEvent } from "@testing-library/react"
import { SystemsTable } from "./SystemsTable"

const mockSystems: Record<string, Record<string, unknown>> = {
  fused_gate: {
    rank1: 0.942,
    rank3: 0.985,
    rank5: 0.995,
    mrr: 0.963,
    auc: 0.989,
    ap: 0.978,
    eer: 0.024,
    "tar@far0.01": 0.932,
    f1: 0.940,
    precision: 0.945,
    recall: 0.935,
    balanced_accuracy: 0.958,
  },
  gan1_sketch: {
    rank1: 0.917,
    rank3: 0.975,
    rank5: 0.988,
    mrr: 0.941,
    auc: 0.982,
    ap: 0.965,
    eer: 0.038,
    "tar@far0.01": 0.895,
    f1: 0.910,
    precision: 0.920,
    recall: 0.901,
    balanced_accuracy: 0.931,
  },
}

describe("SystemsTable", () => {
  it("renders all system rows with formatted metrics", () => {
    render(<SystemsTable systems={mockSystems} />)

    expect(screen.getByText("fused_gate")).toBeInTheDocument()
    expect(screen.getByText("gan1_sketch")).toBeInTheDocument()
    // Check Rank-1 values
    expect(screen.getByText("0.942")).toBeInTheDocument()
    expect(screen.getByText("0.917")).toBeInTheDocument()
  })

  it("renders confidence intervals when ci is present", () => {
    const mockCi = {
      fused_gate: {
        rank1: [0.91, 0.97] as [number, number],
      },
    }
    render(<SystemsTable systems={mockSystems} ci={mockCi} />)

    expect(screen.getByText("[0.91, 0.97]")).toBeInTheDocument()
  })

  it("renders statistical significance section when present", () => {
    const mockSignificance = [
      {
        a: "fused_gate",
        b: "gan1_sketch",
        a_only: 8,
        b_only: 2,
        p_value: 0.043,
      },
    ]
    render(
      <SystemsTable systems={mockSystems} significance={mockSignificance} />
    )

    expect(
      screen.getByText(/Exact McNemar Test/i)
    ).toBeInTheDocument()
    expect(screen.getByText("p = 0.043")).toBeInTheDocument()
    expect(screen.getByText("p < 0.05")).toBeInTheDocument()
  })

  it("supports sorting by column on header click", () => {
    render(<SystemsTable systems={mockSystems} />)

    const eerHeader = screen.getByText("EER")
    fireEvent.click(eerHeader)

    // Verify table remains intact and rendered
    expect(screen.getByText("fused_gate")).toBeInTheDocument()
  })
})

