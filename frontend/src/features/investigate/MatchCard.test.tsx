import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MatchCard } from "./MatchCard";
import type { Match } from "@/api/types";

const mockAboveMatch: Match = {
  rank: 1,
  subject: {
    id: 112,
    subject_code: "f-112-01",
    display_name: "Subject 112",
    split: "test",
    photo_url: "/media/gallery/f-112-01",
    attributes: { sex: "f" },
  },
  cosine: 0.612,
  probability: 0.81,
  above_threshold: true,
  region_scores: {
    eyes: 0.82,
    brows: 0.74,
    nose: 0.69,
    mouth: 0.51,
    jaw: 0.66,
  },
};

const mockBelowMatch: Match = {
  rank: 3,
  subject: {
    id: 140,
    subject_code: "m-140-01",
    display_name: "Subject 140",
    split: "test",
    photo_url: "/media/gallery/m-140-01",
    attributes: { sex: "m" },
  },
  cosine: 0.287,
  probability: 0.04,
  above_threshold: false,
  region_scores: {
    eyes: 0.44,
    brows: 0.49,
    nose: 0.41,
    mouth: 0.39,
    jaw: 0.45,
  },
};

describe("MatchCard", () => {
  it("renders above-threshold match with correct badges and rank", () => {
    const onFeedback = vi.fn();
    const onCompare = vi.fn();

    render(
      <MatchCard
        match={mockAboveMatch}
        threshold={0.3}
        onFeedback={onFeedback}
        onCompare={onCompare}
        reducedMotion={true}
      />
    );

    expect(screen.getByText("#1")).toBeInTheDocument();
    expect(screen.getByText("Subject 112")).toBeInTheDocument();
    expect(screen.getByText("f-112-01")).toBeInTheDocument();
    expect(screen.getByText("Above threshold")).toBeInTheDocument();
    expect(screen.getByText("81%")).toBeInTheDocument();
    expect(screen.getByText("0.612")).toBeInTheDocument();
  });

  it("renders below-threshold match with below-threshold badge", () => {
    const onFeedback = vi.fn();
    const onCompare = vi.fn();

    render(
      <MatchCard
        match={mockBelowMatch}
        threshold={0.3}
        onFeedback={onFeedback}
        onCompare={onCompare}
        reducedMotion={true}
      />
    );

    expect(screen.getByText("#3")).toBeInTheDocument();
    expect(screen.getByText("Subject 140")).toBeInTheDocument();
    expect(screen.getByText("Below threshold")).toBeInTheDocument();
    expect(screen.getByText("4%")).toBeInTheDocument();
  });

  it("renders all 5 region scores", () => {
    render(
      <MatchCard
        match={mockAboveMatch}
        threshold={0.3}
        onFeedback={vi.fn()}
        onCompare={vi.fn()}
        reducedMotion={true}
      />
    );

    expect(screen.getByText("eyes")).toBeInTheDocument();
    expect(screen.getByText("brows")).toBeInTheDocument();
    expect(screen.getByText("nose")).toBeInTheDocument();
    expect(screen.getByText("mouth")).toBeInTheDocument();
    expect(screen.getByText("jaw")).toBeInTheDocument();
    expect(screen.getByText("0.82")).toBeInTheDocument();
    expect(screen.getByText("0.51")).toBeInTheDocument();
  });

  it("fires onFeedback callback with -1 when 'Not him' is clicked", () => {
    const onFeedback = vi.fn();
    render(
      <MatchCard
        match={mockAboveMatch}
        threshold={0.3}
        onFeedback={onFeedback}
        onCompare={vi.fn()}
        reducedMotion={true}
      />
    );

    const notHimBtn = screen.getByRole("button", { name: /not him/i });
    fireEvent.click(notHimBtn);
    expect(onFeedback).toHaveBeenCalledWith(112, -1);
  });

  it("fires onFeedback callback with 1 when 'Likely' is clicked", () => {
    const onFeedback = vi.fn();
    render(
      <MatchCard
        match={mockAboveMatch}
        threshold={0.3}
        onFeedback={onFeedback}
        onCompare={vi.fn()}
        reducedMotion={true}
      />
    );

    const likelyBtn = screen.getByRole("button", { name: /likely/i });
    fireEvent.click(likelyBtn);
    expect(onFeedback).toHaveBeenCalledWith(112, 1);
  });

  it("fires onCompare callback when 'Compare' is clicked", () => {
    const onCompare = vi.fn();
    render(
      <MatchCard
        match={mockAboveMatch}
        threshold={0.3}
        onFeedback={vi.fn()}
        onCompare={onCompare}
        reducedMotion={true}
      />
    );

    const compareBtn = screen.getByRole("button", { name: /compare/i });
    fireEvent.click(compareBtn);
    expect(onCompare).toHaveBeenCalledWith(mockAboveMatch);
  });
});

