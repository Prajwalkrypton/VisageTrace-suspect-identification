import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useDebounce } from "./useDebounce";

describe("useDebounce", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("returns initial value immediately", () => {
    const { result } = renderHook(() => useDebounce("test", 250));
    expect(result.current).toBe("test");
  });

  it("updates value only after specified delay (250 ms)", () => {
    const { result, rerender } = renderHook(
      ({ val, delay }) => useDebounce(val, delay),
      {
        initialProps: { val: "first", delay: 250 },
      }
    );

    expect(result.current).toBe("first");

    // Change input value
    rerender({ val: "second", delay: 250 });

    // Value should not update before 250ms
    act(() => {
      vi.advanceTimersByTime(200);
    });
    expect(result.current).toBe("first");

    // After 250ms has elapsed, value updates
    act(() => {
      vi.advanceTimersByTime(50);
    });
    expect(result.current).toBe("second");
  });

  it("cancels pending timer when value updates rapidly", () => {
    const { result, rerender } = renderHook(
      ({ val, delay }) => useDebounce(val, delay),
      {
        initialProps: { val: "a", delay: 250 },
      }
    );

    rerender({ val: "ab", delay: 250 });
    act(() => {
      vi.advanceTimersByTime(100);
    });
    expect(result.current).toBe("a");

    rerender({ val: "abc", delay: 250 });
    act(() => {
      vi.advanceTimersByTime(150);
    });
    expect(result.current).toBe("a");

    // Finish 250ms after the last change
    act(() => {
      vi.advanceTimersByTime(100);
    });
    expect(result.current).toBe("abc");
  });
});

