import { useState, useCallback } from "react";
import type { FusionMethodIn } from "@/api/types";

export type FusionMode = "auto" | "manual" | "advanced";
export type AdvancedMethod = "quality" | "score" | "sketch_only" | "cctv_only";

export interface InvestigateFormState {
  sketchFile: File | null;
  cctvFile: File | null;
  fusionMode: FusionMode;
  alpha: number;            // used when fusionMode === "manual"
  advancedMethod: AdvancedMethod; // used when fusionMode === "advanced"
  topK: number;
}

export interface InvestigateFormActions {
  setSketchFile: (f: File | null) => void;
  setCctvFile: (f: File | null) => void;
  setFusionMode: (m: FusionMode) => void;
  setAlpha: (a: number) => void;
  setAdvancedMethod: (m: AdvancedMethod) => void;
  setTopK: (k: number) => void;
  buildFormData: () => FormData;
  canRun: boolean;
}

/** Builds a multipart FormData from the current form state for useIdentify. */
export function buildFormDataFromState(state: InvestigateFormState): FormData {
  const fd = new FormData();

  if (state.sketchFile) fd.append("sketch", state.sketchFile);
  if (state.cctvFile) fd.append("cctv", state.cctvFile);

  let fusion: FusionMethodIn;
  if (state.fusionMode === "auto") {
    fusion = "auto";
  } else if (state.fusionMode === "manual") {
    fusion = "fixed";
    fd.append("alpha", String(state.alpha));
  } else {
    // advanced — map AdvancedMethod directly to FusionMethodIn
    fusion = state.advancedMethod;
  }
  fd.append("fusion", fusion);
  fd.append("top_k", String(state.topK));

  return fd;
}

const DEFAULT_STATE: InvestigateFormState = {
  sketchFile: null,
  cctvFile: null,
  fusionMode: "auto",
  alpha: 0.5,
  advancedMethod: "quality",
  topK: 3,
};

export function useInvestigateForm(): InvestigateFormState & InvestigateFormActions {
  const [state, setState] = useState<InvestigateFormState>(DEFAULT_STATE);

  // Ctrl/Cmd+Enter is handled externally by the EvidencePanel (needs the mutation reference).
  // This hook exposes canRun so the caller can wire up the keyboard shortcut.

  const setSketchFile = useCallback((f: File | null) => setState((s) => ({ ...s, sketchFile: f })), []);
  const setCctvFile = useCallback((f: File | null) => setState((s) => ({ ...s, cctvFile: f })), []);
  const setFusionMode = useCallback((m: FusionMode) => setState((s) => ({ ...s, fusionMode: m })), []);
  const setAlpha = useCallback((a: number) => setState((s) => ({ ...s, alpha: a })), []);
  const setAdvancedMethod = useCallback((m: AdvancedMethod) => setState((s) => ({ ...s, advancedMethod: m })), []);
  const setTopK = useCallback((k: number) => setState((s) => ({ ...s, topK: k })), []);
  const buildFormData = useCallback(() => buildFormDataFromState(state), [state]);

  const canRun = state.sketchFile !== null || state.cctvFile !== null;

  return {
    ...state,
    setSketchFile,
    setCctvFile,
    setFusionMode,
    setAlpha,
    setAdvancedMethod,
    setTopK,
    buildFormData,
    canRun,
  };
}

