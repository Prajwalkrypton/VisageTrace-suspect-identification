import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { EnrolDialog } from "./EnrolDialog";

function renderWithClient(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>
  );
}

describe("EnrolDialog Form Validation", () => {
  it("rejects submission when no photo is uploaded", () => {
    const onOpenChange = vi.fn();
    renderWithClient(<EnrolDialog open={true} onOpenChange={onOpenChange} />);

    // Click submit button directly without selecting a photo
    const submitBtn = screen.getByRole("button", { name: /enrol subject/i });
    fireEvent.click(submitBtn);

    // Validation error alert should be visible
    expect(
      screen.getByText(/please upload a portrait photo for enrolment/i)
    ).toBeInTheDocument();
  });

  it("rejects submission when photo is present but display name is empty", async () => {
    const onOpenChange = vi.fn();
    renderWithClient(<EnrolDialog open={true} onOpenChange={onOpenChange} />);

    // Drop/simulate a file
    const file = new File(["dummy image"], "portrait.png", { type: "image/png" });
    const dropzoneInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    expect(dropzoneInput).toBeInTheDocument();

    fireEvent.change(dropzoneInput, { target: { files: [file] } });

    // Wait for the dropzone to process the file and show the preview / Remove button
    await waitFor(
      () => {
        expect(screen.getByRole("button", { name: /remove/i })).toBeInTheDocument();
      },
      { timeout: 5000 }
    );

    const submitBtn = screen.getByRole("button", { name: /enrol subject/i });
    fireEvent.click(submitBtn);

    expect(
      screen.getByText(/subject display name is required/i)
    ).toBeInTheDocument();
  });
});
