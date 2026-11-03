import type { ErrorResponse } from "./types"

const API_BASE = import.meta.env.VITE_API_BASE ?? ""

export class ApiError extends Error {
  status: number
  error: ErrorResponse

  constructor(status: number, error: ErrorResponse) {
    super(error.detail || error.error || `HTTP ${status}`)
    this.name = "ApiError"
    this.status = status
    this.error = error
  }
}

export function mediaUrl(path: string | null | undefined): string {
  if (!path) return ""
  if (path.startsWith("http://") || path.startsWith("https://")) return path
  const normalized = path.startsWith("/") ? path : `/${path}`
  return `${API_BASE}${normalized}`
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorData: ErrorResponse
    try {
      errorData = (await res.json()) as ErrorResponse
    } catch {
      errorData = {
        error: res.statusText || "request_failed",
        detail: `Request failed with status ${res.status}`,
        request_id: null,
      }
    }
    throw new ApiError(res.status, errorData)
  }
  return res.json() as Promise<T>
}

export async function getJSON<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE}${path}`
  const res = await fetch(url, {
    ...options,
    method: "GET",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
  })
  return handleResponse<T>(res)
}

export async function postJSON<T, B = unknown>(
  path: string,
  body: B,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE}${path}`
  const res = await fetch(url, {
    ...options,
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...options.headers,
    },
    body: JSON.stringify(body),
  })
  return handleResponse<T>(res)
}

export async function postMultipart<T>(
  path: string,
  formData: FormData,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE}${path}`
  const res = await fetch(url, {
    ...options,
    method: "POST",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
    body: formData,
  })
  return handleResponse<T>(res)
}

