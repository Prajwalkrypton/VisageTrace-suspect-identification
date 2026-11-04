import {
  useQuery as useTanStackQuery,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query"
import { getJSON, postJSON, postMultipart } from "./client"
import type {
  Artifact,
  DemoSample,
  EvalReport,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  IdentifyResponse,
  Page,
  QueryHistoryItem,
  RunDetail,
  RunSeries,
  RunSummary,
  Subject,
} from "./types"

export function useHealth() {
  return useTanStackQuery({
    queryKey: ["health"],
    queryFn: () => getJSON<HealthResponse>("/api/health"),
    staleTime: 15_000,
    refetchInterval: 30_000,
  })
}

export function useIdentify() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (formData: FormData) =>
      postMultipart<IdentifyResponse>("/api/identify", formData),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["queries"] })
    },
  })
}

export function useQueries(params?: { limit?: number; offset?: number }) {
  const limit = params?.limit ?? 20
  const offset = params?.offset ?? 0
  return useTanStackQuery({
    queryKey: ["queries", limit, offset],
    queryFn: () =>
      getJSON<Page<QueryHistoryItem>>(
        `/api/queries?limit=${limit}&offset=${offset}`,
      ),
    staleTime: 10_000,
  })
}

export function useQueryDetail(queryId: string | undefined) {
  return useTanStackQuery({
    queryKey: ["query", queryId],
    queryFn: () => getJSON<IdentifyResponse>(`/api/queries/${queryId}`),
    enabled: Boolean(queryId),
    staleTime: 60_000,
  })
}

// Alias per structure doc
export { useQueryDetail as useQuery }

export function useFeedback(queryId: string | undefined) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (req: FeedbackRequest) => {
      if (!queryId) throw new Error("query_id is required for feedback")
      return postJSON<FeedbackResponse, FeedbackRequest>(
        `/api/queries/${queryId}/feedback`,
        req,
      )
    },
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: ["query", queryId] })
      queryClient.setQueryData(
        ["query", queryId],
        (prev: IdentifyResponse | undefined) => {
          if (!prev) return prev
          return {
            ...prev,
            round: data.round,
            results: data.results,
          }
        },
      )
    },
  })
}

export function useSubjects(params?: {
  split?: string
  q?: string
  limit?: number
  offset?: number
}) {
  const split = params?.split ? `&split=${encodeURIComponent(params.split)}` : ""
  const q = params?.q ? `&q=${encodeURIComponent(params.q)}` : ""
  const limit = params?.limit ?? 50
  const offset = params?.offset ?? 0

  return useTanStackQuery({
    queryKey: ["subjects", split, q, limit, offset],
    queryFn: () =>
      getJSON<Page<Subject>>(
        `/api/subjects?limit=${limit}&offset=${offset}${split}${q}`,
      ),
    staleTime: 60_000,
  })
}

export function useEnrol() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (formData: FormData) =>
      postMultipart<Subject>("/api/subjects", formData),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["subjects"] })
      queryClient.invalidateQueries({ queryKey: ["health"] })
    },
  })
}

export function useRuns() {
  return useTanStackQuery({
    queryKey: ["runs"],
    queryFn: () => getJSON<RunSummary[]>("/api/runs"),
    staleTime: 60_000,
  })
}

export function useRun(runId: string | undefined) {
  return useTanStackQuery({
    queryKey: ["run", runId],
    queryFn: () => getJSON<RunDetail>(`/api/runs/${runId}`),
    enabled: Boolean(runId),
    staleTime: 60_000,
  })
}

export function useRunSeries(
  runId: string | undefined,
  level: "epoch" | "step" = "epoch",
  metrics?: string[],
) {
  const metricsParam = metrics?.length
    ? `&metrics=${encodeURIComponent(metrics.join(","))}`
    : ""
  return useTanStackQuery({
    queryKey: ["run-series", runId, level, metrics],
    queryFn: () =>
      getJSON<RunSeries>(
        `/api/runs/${runId}/series?level=${level}${metricsParam}`,
      ),
    enabled: Boolean(runId),
    staleTime: 60_000,
  })
}

export function useRunArtifacts(runId: string | undefined) {
  return useTanStackQuery({
    queryKey: ["run-artifacts", runId],
    queryFn: () => getJSON<Artifact[]>(`/api/runs/${runId}/artifacts`),
    enabled: Boolean(runId),
    staleTime: 60_000,
  })
}

export function useEvalReport(name: string | undefined) {
  return useTanStackQuery({
    queryKey: ["eval", name],
    queryFn: () => getJSON<EvalReport>(`/api/eval/${name}`),
    enabled: Boolean(name),
    staleTime: 60_000,
  })
}

export function useDemoSamples() {
  return useTanStackQuery({
    queryKey: ["demo-samples"],
    queryFn: () => getJSON<DemoSample[]>("/api/demo/samples"),
    staleTime: Infinity,
  })
}

