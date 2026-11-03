import { useState, useEffect, useCallback, useRef } from "react";
import { useReducedMotion } from "motion/react";
import type { IdentifyResponse } from "@/api/types";
import { buildRevealSchedule, totalDuration, type RevealStep } from "./revealSchedule";

export type PipelinePhase = "idle" | "processing" | "revealing" | "done";

export interface PipelineAnimationState {
  revealed: Set<string>;
  phase: PipelinePhase;
  stepDurations: Map<string, number>;
  replay: () => void;
  reducedMotion: boolean;
}

export function usePipelineAnimation(
  response: IdentifyResponse | null,
  isPending: boolean
): PipelineAnimationState {
  const reducedMotion = Boolean(useReducedMotion());
  const [phase, setPhase] = useState<PipelinePhase>("idle");
  const [revealed, setRevealed] = useState<Set<string>>(new Set());
  const [stepDurations, setStepDurations] = useState<Map<string, number>>(new Map());
  const timersRef = useRef<ReturnType<typeof setTimeout>[]>([]);

  const clearTimers = useCallback(() => {
    timersRef.current.forEach(clearTimeout);
    timersRef.current = [];
  }, []);

  const startAnimation = useCallback(
    (res: IdentifyResponse) => {
      clearTimers();
      const steps: RevealStep[] = buildRevealSchedule(res, reducedMotion);
      const durations = new Map<string, number>();
      steps.forEach((s) => durations.set(s.key, s.durationMs));
      setStepDurations(durations);

      if (reducedMotion) {
        // Instant reveal
        setRevealed(new Set(steps.map((s) => s.key)));
        setPhase("done");
        return;
      }

      setRevealed(new Set());
      setPhase("revealing");

      // Schedule each step
      steps.forEach((step) => {
        const timer = setTimeout(() => {
          setRevealed((prev) => {
            const next = new Set(prev);
            next.add(step.key);
            return next;
          });
        }, step.startMs);
        timersRef.current.push(timer);
      });

      // Mark done at total duration
      const totalMs = totalDuration(steps);
      const doneTimer = setTimeout(() => {
        setPhase("done");
      }, totalMs);
      timersRef.current.push(doneTimer);
    },
    [clearTimers, reducedMotion]
  );

  // Reaction to query states
  useEffect(() => {
    if (isPending) {
      clearTimers();
      setPhase("processing");
      setRevealed(new Set());
    } else if (response) {
      startAnimation(response);
    } else {
      clearTimers();
      setPhase("idle");
      setRevealed(new Set());
    }
    return () => clearTimers();
  }, [isPending, response, clearTimers, startAnimation]);

  const replay = useCallback(() => {
    if (response) {
      startAnimation(response);
    }
  }, [response, startAnimation]);

  return {
    revealed,
    phase,
    stepDurations,
    replay,
    reducedMotion,
  };
}
