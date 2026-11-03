import { describe, it, expect, vi } from "vitest"
import { render, screen } from "@testing-library/react"
import { MetricChart } from "./MetricChart"

vi.mock("recharts", async () => {
  const original = await vi.importActual<Record<string, unknown>>("recharts")
  return {
    ...original,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) => (
      <div data-testid="responsive-container">{children}</div>
    ),
  }
})

describe("MetricChart", () => {
  it("renders null (nothing) when all series are absent or empty", () => {
    const { container } = render(
      <MetricChart
        title="Empty Metric"
        series={[
          { name: "empty_1", points: [] },
          { name: "empty_2", points: null },
        ]}
      />
    )
    expect(container.firstChild).toBeNull()
  })

  it("renders chart when at least one series has points", () => {
    render(
      <MetricChart
        title="Valid Metric"
        series={[
          { name: "present", points: [{ x: 1, y: 0.5 }, { x: 2, y: 0.8 }] },
          { name: "absent", points: [] },
        ]}
      />
    )
    expect(screen.getByText("Valid Metric")).toBeInTheDocument()
    expect(screen.getByTestId("responsive-container")).toBeInTheDocument()
  })

  it("renders smoothing and log-y controls when allowed", () => {
    render(
      <MetricChart
        title="Loss Chart"
        allowSmoothing
        allowLogY
        series={[
          { name: "loss", points: [{ x: 1, y: 2.5 }, { x: 2, y: 1.2 }] },
        ]}
      />
    )
    expect(screen.getByText("Smooth")).toBeInTheDocument()
    expect(screen.getByText(/log y/i)).toBeInTheDocument()
  })
})
