// Reference MSW v2 handlers (type-checked against msw and src/api/types.ts).
// Target: frontend/src/mocks/handlers.ts. Extend, do not change the response shapes.
import { http, HttpResponse, delay } from "msw";
import type {
  Artifact, DemoSample, EvalReport, FeedbackRequest, FeedbackResponse, HealthResponse, IdentifyResponse,
  Page, QueryHistoryItem, RunDetail, RunSeries, RunSummary, Subject,
} from "../api/types";
import identify from "./fixtures/identify_response.json";
import health from "./fixtures/health.json";
import queriesPage from "./fixtures/queries_page.json";
import feedback from "./fixtures/feedback_response.json";
import runs from "./fixtures/runs.json";
import runDetail from "./fixtures/run_detail.json";
import runSeries from "./fixtures/run_series.json";
import runArtifacts from "./fixtures/run_artifacts.json";
import evalReport from "./fixtures/eval_report.json";
import demoSamples from "./fixtures/demo_samples.json";

const API = import.meta.env.VITE_API_BASE ?? "";

function placeholderSvg(label: string): string {
  const safe = label.replace(/[<>&"]/g, "");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#18181b"/><rect x="0.5" y="0.5" width="255" height="255" fill="none" stroke="#27272a"/>
  <ellipse cx="128" cy="118" rx="58" ry="74" fill="none" stroke="#3f3f46" stroke-width="2"/>
  <text x="128" y="236" fill="#a1a1aa" font-family="monospace" font-size="10" text-anchor="middle">${safe}</text></svg>`;
}

const subjects: Subject[] = Array.from({ length: 188 }, (_, i) => {
  const code = `s-${String(i + 1).padStart(3, "0")}`;
  return {
    id: i + 1, subject_code: code, display_name: `Subject ${String(i + 1).padStart(3, "0")}`,
    split: i < 76 ? "train" : i < 88 ? "val" : "test", photo_url: `/media/gallery/${code}`, attributes: {},
  };
});

export const handlers = [
  http.get(`${API}/api/health`, () => HttpResponse.json(health as HealthResponse)),

  http.post(`${API}/api/identify`, async () => {
    await delay(900);
    const body = structuredClone(identify) as IdentifyResponse;
    const id = crypto.randomUUID();
    body.query_id = id;
    body.created_at = new Date().toISOString();
    body.stages = body.stages.map((s) => ({ ...s, image_url: `/media/queries/${id}/${s.key}.png` }));
    return HttpResponse.json(body);
  }),

  http.get(`${API}/api/queries`, ({ request }) => {
    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit") ?? 20);
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const page = queriesPage as Page<QueryHistoryItem>;
    return HttpResponse.json({ ...page, items: page.items.slice(offset, offset + limit), limit, offset });
  }),

  http.get(`${API}/api/queries/:id`, ({ params }) =>
    HttpResponse.json({ ...(identify as IdentifyResponse), query_id: String(params.id) })),

  http.post(`${API}/api/queries/:id/feedback`, async ({ request, params }) => {
    const fb = (await request.json()) as FeedbackRequest;
    const base = feedback as FeedbackResponse;
    const kept = base.results.filter((r) => !(fb.label === -1 && r.subject.id === fb.subject_id));
    const results = kept.map((r, i) => ({ ...r, rank: i + 1 }));
    return HttpResponse.json({ query_id: String(params.id), round: base.round, results } satisfies FeedbackResponse);
  }),

  http.get(`${API}/api/subjects`, ({ request }) => {
    const url = new URL(request.url);
    const split = url.searchParams.get("split");
    const q = (url.searchParams.get("q") ?? "").toLowerCase();
    const limit = Number(url.searchParams.get("limit") ?? 50);
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const items = subjects.filter((s) => (!split || s.split === split) &&
      (!q || s.subject_code.includes(q) || s.display_name.toLowerCase().includes(q)));
    return HttpResponse.json({ items: items.slice(offset, offset + limit), total: items.length, limit, offset } satisfies Page<Subject>);
  }),

  http.get(`${API}/api/runs`, () => HttpResponse.json(runs as RunSummary[])),
  http.get(`${API}/api/runs/:runId`, ({ params }) =>
    HttpResponse.json({ ...(runDetail as RunDetail), run_id: String(params.runId) })),
  http.get(`${API}/api/runs/:runId/series`, () => HttpResponse.json(runSeries as RunSeries)),
  http.get(`${API}/api/runs/:runId/artifacts`, () => HttpResponse.json(runArtifacts as Artifact[])),
  http.get(`${API}/api/eval/:name`, ({ params }) =>
    HttpResponse.json({ ...(evalReport as EvalReport), name: String(params.name) })),
  http.get(`${API}/api/demo/samples`, () => HttpResponse.json(demoSamples as DemoSample[])),

  http.get(`${API}/media/*`, ({ request }) =>
    new HttpResponse(placeholderSvg(new URL(request.url).pathname.split("/").slice(-2).join("/")), {
      headers: { "Content-Type": "image/svg+xml" },
    })),
];
