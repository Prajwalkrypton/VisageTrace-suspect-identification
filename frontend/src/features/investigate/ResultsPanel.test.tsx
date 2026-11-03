import { describe, it, expect } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ResultsPanel } from "./ResultsPanel";
import fixture from "../../mocks/fixtures/identify_response.json";
import type { IdentifyResponse } from "@/api/types";

function renderWithClient(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>
  );
}

describe("ResultsPanel & Feedback with MSW", () => {
  it("renders match candidates from identify response", () => {
    const res = fixture as IdentifyResponse;
    renderWithClient(<ResultsPanel response={res} isPending={false} />);

    expect(screen.getByText("Subject 112")).toBeInTheDocument();
    expect(screen.getByText("Subject 087")).toBeInTheDocument();
    expect(screen.getByText("Subject 140")).toBeInTheDocument();
  });

  it(
    "submitting 'Not him' feedback triggers MSW rerank and removes rejected card",
    async () => {
      const res = fixture as IdentifyResponse;
      renderWithClient(<ResultsPanel response={res} isPending={false} />);

      // Click "Not him" on Subject 112
      const notHimButtons = screen.getAllByRole("button", { name: /not him/i });
      expect(notHimButtons.length).toBe(3);

      fireEvent.click(notHimButtons[0]);

      // Subject 112 should be removed after feedback rerank
      await waitFor(
        () => {
          expect(screen.queryByText("Subject 112")).not.toBeInTheDocument();
        },
        { timeout: 10000 }
      );

      // Subject 087 and 140 remain, and round badge appears
      expect(screen.getByText("Subject 087")).toBeInTheDocument();
      expect(screen.getByText(/Round/i)).toBeInTheDocument();
    },
    15000
  );
});
