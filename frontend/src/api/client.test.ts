import { describe, it, expect } from "vitest"
import { http, HttpResponse } from "msw"
import { server } from "../mocks/server"
import { getJSON, mediaUrl, ApiError } from "./client"

describe("api client", () => {
  it("formats media URLs properly", () => {
    expect(mediaUrl("/media/queries/test.png")).toBe("/media/queries/test.png")
    expect(mediaUrl("media/queries/test.png")).toBe("/media/queries/test.png")
    expect(mediaUrl("http://example.com/photo.png")).toBe(
      "http://example.com/photo.png",
    )
    expect(mediaUrl(null)).toBe("")
    expect(mediaUrl(undefined)).toBe("")
  })

  it("fetches JSON and parses response", async () => {
    const data = await getJSON<{ status: string }>("/api/health")
    expect(data.status).toBe("ok")
  })

  it("maps 422 error response into ApiError with detail and request_id", async () => {
    server.use(
      http.get("/api/test-error", () =>
        HttpResponse.json(
          {
            error: "no_face_detected",
            detail: "No face found in the CCTV image. Try a tighter crop.",
            request_id: "req-7f3a",
          },
          { status: 422 },
        ),
      ),
    )

    try {
      await getJSON("/api/test-error")
      expect.fail("Should have thrown ApiError")
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError)
      const apiErr = err as ApiError
      expect(apiErr.status).toBe(422)
      expect(apiErr.error.error).toBe("no_face_detected")
      expect(apiErr.error.detail).toBe(
        "No face found in the CCTV image. Try a tighter crop.",
      )
      expect(apiErr.error.request_id).toBe("req-7f3a")
    }
  })

  it("handles non-JSON error response gracefully", async () => {
    server.use(
      http.get("/api/test-bad", () =>
        new HttpResponse("Bad Gateway", {
          status: 502,
          statusText: "Bad Gateway",
        }),
      ),
    )

    try {
      await getJSON("/api/test-bad")
      expect.fail("Should have thrown ApiError")
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError)
      const apiErr = err as ApiError
      expect(apiErr.status).toBe(502)
      expect(apiErr.error.error).toBe("Bad Gateway")
    }
  })
})

