import { describe, it, expect } from "vitest";
import { buildFormDataFromState } from "./useInvestigateForm";
import type { InvestigateFormState } from "./useInvestigateForm";

function makeFile(name: string): File {
  return new File(["data"], name, { type: "image/png" });
}

const sketchFile = makeFile("sketch.png");
const cctvFile = makeFile("cctv.png");

describe("buildFormDataFromState", () => {
  it("Auto mode: sends fusion=auto, top_k, both images", () => {
    const state: InvestigateFormState = {
      sketchFile,
      cctvFile,
      fusionMode: "auto",
      alpha: 0.5,
      advancedMethod: "quality",
      topK: 3,
    };
    const fd = buildFormDataFromState(state);
    expect(fd.get("fusion")).toBe("auto");
    expect(fd.get("alpha")).toBeNull(); // not appended in auto mode
    expect(fd.get("top_k")).toBe("3");
    expect(fd.get("sketch")).toBe(sketchFile);
    expect(fd.get("cctv")).toBe(cctvFile);
  });

  it("Manual mode alpha=0.7: sends fusion=fixed and alpha=0.7", () => {
    const state: InvestigateFormState = {
      sketchFile,
      cctvFile: null,
      fusionMode: "manual",
      alpha: 0.7,
      advancedMethod: "quality",
      topK: 3,
    };
    const fd = buildFormDataFromState(state);
    expect(fd.get("fusion")).toBe("fixed");
    expect(fd.get("alpha")).toBe("0.7");
    expect(fd.get("top_k")).toBe("3");
    expect(fd.get("sketch")).toBe(sketchFile);
    expect(fd.get("cctv")).toBeNull(); // not uploaded
  });

  it("Advanced score mode: sends fusion=score, no alpha", () => {
    const state: InvestigateFormState = {
      sketchFile,
      cctvFile,
      fusionMode: "advanced",
      alpha: 0.5,
      advancedMethod: "score",
      topK: 5,
    };
    const fd = buildFormDataFromState(state);
    expect(fd.get("fusion")).toBe("score");
    expect(fd.get("alpha")).toBeNull();
    expect(fd.get("top_k")).toBe("5");
  });

  it("Advanced sketch_only mode: sends fusion=sketch_only", () => {
    const state: InvestigateFormState = {
      sketchFile,
      cctvFile: null,
      fusionMode: "advanced",
      alpha: 0.5,
      advancedMethod: "sketch_only",
      topK: 1,
    };
    const fd = buildFormDataFromState(state);
    expect(fd.get("fusion")).toBe("sketch_only");
    expect(fd.get("cctv")).toBeNull();
    expect(fd.get("top_k")).toBe("1");
  });
});

