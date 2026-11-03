import { renderHook, waitFor } from "@testing-library/react"
import { describe, it, expect } from "vitest"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import type { ReactNode } from "react"
import { useHealth, useQueries, useDemoSamples } from "./hooks"

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  })
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>
        {children}
      </QueryClientProvider>
    )
  }
}

describe("api hooks with MSW", () => {
  it("useHealth returns health fixture data", async () => {
    const { result } = renderHook(() => useHealth(), {
      wrapper: createWrapper(),
    })

    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(result.current.data?.status).toBe("ok")
    expect(result.current.data?.model_version).toBe("mock-0.1")
    expect(result.current.data?.gallery_size).toBe(188)
  })

  it("useQueries returns paginated query history fixture", async () => {
    const { result } = renderHook(() => useQueries({ limit: 10, offset: 0 }), {
      wrapper: createWrapper(),
    })

    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(result.current.data?.items).toBeDefined()
    expect(result.current.data?.limit).toBe(10)
  })

  it("useDemoSamples returns demo samples list", async () => {
    const { result } = renderHook(() => useDemoSamples(), {
      wrapper: createWrapper(),
    })

    await waitFor(() => expect(result.current.isSuccess).toBe(true))
    expect(result.current.data?.length).toBeGreaterThan(0)
    expect(result.current.data?.[0].title).toBeDefined()
  })
})

