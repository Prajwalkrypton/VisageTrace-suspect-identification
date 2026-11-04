// Reference MSW v2 handlers (type-checked against msw and src/api/types.ts).
// Target: frontend/src/mocks/handlers.ts. Extend, do not change the response shapes.
import { http, HttpResponse, delay } from "msw"
import type {
  Artifact,
  DemoSample,
  ErrorResponse,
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
} from "../api/types"
import identify from "./fixtures/identify_response.json"
import health from "./fixtures/health.json"
import queriesPage from "./fixtures/queries_page.json"
import feedback from "./fixtures/feedback_response.json"
import runs from "./fixtures/runs.json"
import runDetail from "./fixtures/run_detail.json"
import runArtifacts from "./fixtures/run_artifacts.json"
import demoSamples from "./fixtures/demo_samples.json"

const API = import.meta.env.VITE_API_BASE ?? ""

function placeholderSvg(label: string): string {
  const safe = label.replace(/[<>&"]/g, "")
  return `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#18181b"/><rect x="0.5" y="0.5" width="255" height="255" fill="none" stroke="#27272a"/>
  <ellipse cx="128" cy="118" rx="58" ry="74" fill="none" stroke="#3f3f46" stroke-width="2"/>
  <text x="128" y="236" fill="#a1a1aa" font-family="monospace" font-size="10" text-anchor="middle">${safe}</text></svg>`
}

const subjects: Subject[] = Array.from({ length: 188 }, (_, i) => {
  const code = `s-${String(i + 1).padStart(3, "0")}`
  return {
    id: i + 1,
    subject_code: code,
    display_name: `Subject ${String(i + 1).padStart(3, "0")}`,
    split: i < 76 ? "train" : i < 88 ? "val" : "test",
    photo_url: `/media/gallery/${code}`,
    attributes: {},
  }
})

export const handlers = [
  http.get(`${API}/api/health`, () =>
    HttpResponse.json(health as HealthResponse),
  ),

  http.post(`${API}/api/identify`, async () => {
    await delay(900)
    const body = structuredClone(identify) as IdentifyResponse
    const id = crypto.randomUUID()
    body.query_id = id
    body.created_at = new Date().toISOString()
    body.stages = body.stages.map((s) => ({
      ...s,
      image_url: `/media/queries/${id}/${s.key}.png`,
    }))
    return HttpResponse.json(body)
  }),

  http.get(`${API}/api/queries`, ({ request }) => {
    const url = new URL(request.url)
    const limit = Number(url.searchParams.get("limit") ?? 20)
    const offset = Number(url.searchParams.get("offset") ?? 0)
    const page = queriesPage as Page<QueryHistoryItem>
    return HttpResponse.json({
      ...page,
      items: page.items.slice(offset, offset + limit),
      limit,
      offset,
    })
  }),

  http.get(`${API}/api/queries/:id`, ({ params }) =>
    HttpResponse.json({
      ...(identify as IdentifyResponse),
      query_id: String(params.id),
    }),
  ),

  http.post(`${API}/api/queries/:id/feedback`, async ({ request, params }) => {
    const fb = (await request.json()) as FeedbackRequest
    const base = feedback as FeedbackResponse
    const kept = base.results.filter(
      (r) => !(fb.label === -1 && r.subject.id === fb.subject_id),
    )
    const results = kept.map((r, i) => ({ ...r, rank: i + 1 }))
    return HttpResponse.json({
      query_id: String(params.id),
      round: base.round,
      results,
    } satisfies FeedbackResponse)
  }),

  http.get(`${API}/api/subjects`, ({ request }) => {
    const url = new URL(request.url)
    const split = url.searchParams.get("split")
    const q = (url.searchParams.get("q") ?? "").toLowerCase()
    const limit = Number(url.searchParams.get("limit") ?? 50)
    const offset = Number(url.searchParams.get("offset") ?? 0)
    const items = subjects.filter(
      (s) =>
        (!split || s.split === split) &&
        (!q ||
          s.subject_code.includes(q) ||
          s.display_name.toLowerCase().includes(q)),
    )
    return HttpResponse.json({
      items: items.slice(offset, offset + limit),
      total: items.length,
      limit,
      offset,
    } satisfies Page<Subject>)
  }),

  http.get(`${API}/api/subjects/:id`, ({ params }) => {
    const id = Number(params.id)
    const found = subjects.find((s) => s.id === id)
    if (!found) {
      return HttpResponse.json(
        {
          error: "not_found",
          detail: `Subject ${id} not found`,
          request_id: `req-${Date.now()}`,
        } satisfies ErrorResponse,
        { status: 404 },
      )
    }
    return HttpResponse.json(found)
  }),

  http.post(`${API}/api/subjects`, async ({ request }) => {
    const formData = await request.formData()
    const displayName =
      (formData.get("display_name") as string) || "Enrolled Subject"
    const attributesRaw = (formData.get("attributes") as string) || "{}"
    let attributes = {}
    try {
      attributes = JSON.parse(attributesRaw)
    } catch {
      attributes = {}
    }
    const newId = subjects.length + 1
    const code = `s-${String(newId).padStart(3, "0")}`
    const newSubject: Subject = {
      id: newId,
      subject_code: code,
      display_name: displayName,
      split: "enrolled",
      photo_url: `/media/gallery/${code}`,
      attributes,
    }
    subjects.unshift(newSubject)
    return HttpResponse.json(newSubject, { status: 201 })
  }),

  http.get(`${API}/api/runs`, () => {
    const allRuns: RunSummary[] = [
      ...(runs as RunSummary[]),
      {
        run_id: "20261102-1400_M3_cctv_deocclusion",
        phase: "M3",
        title: "GAN 2.0 de-occlusion (MOCK)",
        started_at: "2026-11-02T15:00:00Z",
        best_epoch: 85,
        best: { val_rank1: 0.942, val_rank3: 0.985, val_auc: 0.989, val_mask_iou: 0.74 },
      },
      {
        run_id: "20261102-1800_M4_gated_fusion",
        phase: "M4",
        title: "Learned Gated Fusion (MOCK)",
        started_at: "2026-11-02T19:00:00Z",
        best_epoch: 45,
        best: { val_rank1: 0.965, val_rank3: 0.995, val_auc: 0.994 },
      },
    ];
    return HttpResponse.json(allRuns);
  }),
  http.get(`${API}/api/runs/:runId`, ({ params }) => {
    const isM3 = String(params.runId).includes("M3");
    return HttpResponse.json({
      ...(runDetail as RunDetail),
      run_id: String(params.runId),
      phase: isM3 ? "M3" : "M2",
      title: isM3 ? "GAN 2.0 de-occlusion (MOCK)" : (runDetail as RunDetail).title,
      best: {
        val_rank1: 0.917,
        val_rank3: 0.975,
        val_auc: 0.982,
        val_id_cos: 0.741,
        ...(isM3 ? { val_mask_iou: 0.74 } : {}),
      },
    });
  }),
  http.get(`${API}/api/runs/:runId/series`, ({ request, params }) => {
    const url = new URL(request.url);
    const level = (url.searchParams.get("level") ?? "epoch") as "epoch" | "step";
    const isM3 = String(params.runId).includes("M3");

    // Generate smooth plausible curves per context/01_pages_spec.md
    if (level === "step") {
      const stepCount = 40;
      const steps = Array.from({ length: stepCount }, (_, i) => (i + 1) * 25);
      const decay = (start: number, end: number, i: number) =>
        Number((start * Math.exp(-0.06 * i) + end).toFixed(4));
      const ramp = (start: number, end: number, i: number) =>
        Number((start + ((end - start) * i) / (stepCount - 1)).toFixed(4));

      return HttpResponse.json({
        run_id: String(params.runId),
        level: "step",
        series: {
          g_total: steps.map((x, i) => ({ x, y: decay(12.0, 2.1, i) })),
          g_adv: steps.map((x, i) => ({ x, y: decay(1.5, 0.7, i) })),
          g_l1: steps.map((x, i) => ({ x, y: decay(0.45, 0.12, i) })),
          g_vgg: steps.map((x, i) => ({ x, y: decay(0.85, 0.22, i) })),
          g_id: steps.map((x, i) => ({ x, y: decay(0.75, 0.18, i) })),
          g_nce: steps.map((x, i) => ({ x, y: decay(2.5, 0.65, i) })),
          g_mask: isM3
            ? steps.map((x, i) => ({ x, y: decay(0.65, 0.08, i) }))
            : [],
          w_id: steps.map((x, i) => ({ x, y: i < 15 ? ramp(0, 5, i) : 5.0 })),
          w_nce: steps.map((x) => ({ x, y: 1.0 })),
          d_total: steps.map((x, i) => ({ x, y: decay(1.7, 0.52, i) })),
          d_real: steps.map((x, i) => ({ x, y: decay(0.85, 0.26, i) })),
          d_fake: steps.map((x, i) => ({ x, y: decay(0.85, 0.26, i) })),
          d_real_mean: steps.map((x, i) => ({ x, y: ramp(0.58, 0.88, i) })),
          d_fake_mean: steps.map((x, i) => ({ x, y: ramp(0.42, 0.11, i) })),
        },
      } satisfies RunSeries);
    }

    // Epoch level series
    const epochCount = 20;
    const epochs = Array.from({ length: epochCount }, (_, i) => i + 1);
    const grow = (start: number, end: number, i: number) =>
      Number((start + (end - start) * (1 - Math.exp(-0.18 * i))).toFixed(4));
    const shrink = (start: number, end: number, i: number) =>
      Number((end + (start - end) * Math.exp(-0.2 * i)).toFixed(4));

    return HttpResponse.json({
      run_id: String(params.runId),
      level: "epoch",
      series: {
        train_rank1: epochs.map((x, i) => ({ x, y: grow(0.35, 0.95, i) })),
        val_rank1: epochs.map((x, i) => ({ x, y: grow(0.30, 0.917, i) })),
        val_rank3: epochs.map((x, i) => ({ x, y: grow(0.50, 0.98, i) })),
        val_id_cos: epochs.map((x, i) => ({ x, y: grow(0.40, 0.741, i) })),
        val_ssim: epochs.map((x, i) => ({ x, y: grow(0.65, 0.865, i) })),
        val_lpips: epochs.map((x, i) => ({ x, y: shrink(0.42, 0.23, i) })),
        val_psnr: epochs.map((x, i) => ({ x, y: grow(21.0, 28.5, i) })),
        val_auc: epochs.map((x, i) => ({ x, y: grow(0.80, 0.985, i) })),
        val_ap: epochs.map((x, i) => ({ x, y: grow(0.72, 0.965, i) })),
        val_f1: epochs.map((x, i) => ({ x, y: grow(0.65, 0.92, i) })),
        val_precision: epochs.map((x, i) => ({ x, y: grow(0.68, 0.935, i) })),
        val_recall: epochs.map((x, i) => ({ x, y: grow(0.62, 0.91, i) })),
        val_accuracy: epochs.map((x, i) => ({ x, y: grow(0.70, 0.942, i) })),
        ...(isM3
          ? {
              val_mask_iou: epochs.map((x, i) => ({ x, y: grow(0.35, 0.76, i) })),
              val_mask_dice: epochs.map((x, i) => ({ x, y: grow(0.48, 0.86, i) })),
              val_mask_f1: epochs.map((x, i) => ({ x, y: grow(0.48, 0.86, i) })),
            }
          : {}),
      },
    } satisfies RunSeries);
  }),
  http.get(`${API}/api/runs/:runId/artifacts`, ({ params }) => {
    const baseArtifacts: Artifact[] = [
      ...(runArtifacts as Artifact[]),
      // Samples sorted by epoch for SampleScrubber
      { kind: "sample", name: "Epoch 10 preview", url: `/media/runs/${params.runId}/samples/epoch_010.png` },
      { kind: "sample", name: "Epoch 25 preview", url: `/media/runs/${params.runId}/samples/epoch_025.png` },
      { kind: "sample", name: "Epoch 50 preview", url: `/media/runs/${params.runId}/samples/epoch_050.png` },
      { kind: "sample", name: "Epoch 80 preview", url: `/media/runs/${params.runId}/samples/epoch_080.png` },
      { kind: "sample", name: "Epoch 110 preview", url: `/media/runs/${params.runId}/samples/epoch_110.png` },
      { kind: "sample", name: "Epoch 140 preview", url: `/media/runs/${params.runId}/samples/epoch_140.png` },
      // Anomalies markdown report
      { kind: "report", name: "anomalies.md", url: `/media/runs/${params.runId}/anomalies.md` },
    ];
    return HttpResponse.json(baseArtifacts);
  }),
  http.get(`${API}/api/eval/:name`, ({ params }) => {
    const name = String(params.name || "val_final")
    const isTestFinal = name === "test_final"

    const makeCmc = (r1: number, topK: number = 20) => {
      const pts: number[] = []
      let curr = r1
      for (let k = 1; k <= topK; k++) {
        pts.push(Number(curr.toFixed(3)))
        curr = curr + (1.0 - curr) * 0.35
      }
      return pts
    }

    const makeRoc = (auc: number, pointsCount: number = 25) => {
      const fprs: number[] = []
      const tprs: number[] = []
      for (let i = 0; i < pointsCount; i++) {
        // Log-spaced FPR from 0.0001 (1e-4) to 1.0
        const logFpr = -4 + (4 * i) / (pointsCount - 1)
        const fpr = Number(Math.pow(10, logFpr).toFixed(6))
        // TPR approximates power curve based on AUC
        const tpr = Number(Math.min(1.0, Math.pow(fpr, 1 - auc * 0.85) + 0.1 * auc).toFixed(4))
        fprs.push(fpr)
        tprs.push(tpr)
      }
      return { fpr: fprs, tpr: tprs }
    }

    const systems: Record<string, Record<string, unknown>> = {
      fused_gate: {
        rank1: 0.942, rank3: 0.985, rank5: 0.995, mrr: 0.963, auc: 0.989, ap: 0.978,
        eer: 0.024, "tar@far0.01": 0.932, accuracy: 0.965, balanced_accuracy: 0.958,
        precision: 0.945, recall: 0.935, f1: 0.940, threshold: 0.62,
        cmc: makeCmc(0.942),
        roc: makeRoc(0.989),
      },
      gan1_sketch: {
        rank1: 0.917, rank3: 0.975, rank5: 0.988, mrr: 0.941, auc: 0.982, ap: 0.965,
        eer: 0.038, "tar@far0.01": 0.895, accuracy: 0.940, balanced_accuracy: 0.931,
        precision: 0.920, recall: 0.901, f1: 0.910, threshold: 0.65,
        cmc: makeCmc(0.917),
        roc: makeRoc(0.982),
      },
      gan2_cctv: {
        rank1: 0.895, rank3: 0.958, rank5: 0.975, mrr: 0.925, auc: 0.974, ap: 0.950,
        eer: 0.045, "tar@far0.01": 0.865, accuracy: 0.925, balanced_accuracy: 0.915,
        precision: 0.900, recall: 0.870, f1: 0.885, threshold: 0.66,
        cmc: makeCmc(0.895),
        roc: makeRoc(0.974),
      },
      fused_fixed: {
        rank1: 0.928, rank3: 0.978, rank5: 0.990, mrr: 0.950, auc: 0.984, ap: 0.970,
        eer: 0.030, "tar@far0.01": 0.910, accuracy: 0.950, balanced_accuracy: 0.942,
        precision: 0.930, recall: 0.915, f1: 0.922, threshold: 0.64,
        cmc: makeCmc(0.928),
        roc: makeRoc(0.984),
      },
      fused_score: {
        rank1: 0.932, rank3: 0.980, rank5: 0.992, mrr: 0.954, auc: 0.986, ap: 0.973,
        eer: 0.027, "tar@far0.01": 0.918, accuracy: 0.955, balanced_accuracy: 0.948,
        precision: 0.935, recall: 0.920, f1: 0.928, threshold: 0.63,
        cmc: makeCmc(0.932),
        roc: makeRoc(0.986),
      },
      raw_sketch: {
        rank1: 0.885, rank3: 0.942, rank5: 0.965, mrr: 0.910, auc: 0.968, ap: 0.942,
        eer: 0.052, "tar@far0.01": 0.840, accuracy: 0.915, balanced_accuracy: 0.904,
        precision: 0.890, recall: 0.860, f1: 0.875, threshold: 0.68,
        cmc: makeCmc(0.885),
        roc: makeRoc(0.968),
      },
      gfpgan_cctv: {
        rank1: 0.865, rank3: 0.930, rank5: 0.950, mrr: 0.895, auc: 0.955, ap: 0.925,
        eer: 0.062, "tar@far0.01": 0.810, accuracy: 0.895, balanced_accuracy: 0.880,
        precision: 0.870, recall: 0.830, f1: 0.850, threshold: 0.70,
        cmc: makeCmc(0.865),
        roc: makeRoc(0.955),
      },
      raw_cctv: {
        rank1: 0.820, rank3: 0.890, rank5: 0.920, mrr: 0.850, auc: 0.930, ap: 0.890,
        eer: 0.085, "tar@far0.01": 0.740, accuracy: 0.860, balanced_accuracy: 0.840,
        precision: 0.830, recall: 0.780, f1: 0.805, threshold: 0.72,
        cmc: makeCmc(0.820),
        roc: makeRoc(0.930),
      },
    }

    const payload: Record<string, unknown> = {
      name,
      split: isTestFinal ? "test" : "val",
      model_version: "v2.0-rc3",
      gallery_size: 100,
      note: "MOCK benchmark evaluation figures for UI validation.",
      systems,
      per_cell_rank1: {
        fused_gate: {
          "none/clean": 0.995, "none/degraded": 0.965,
          "sunglasses/clean": 0.955, "sunglasses/degraded": 0.920,
          "mask/clean": 0.945, "mask/degraded": 0.905,
          "both/clean": 0.910, "both/degraded": 0.855,
        },
        gan1_sketch: {
          "none/clean": 0.970, "none/degraded": 0.930,
          "sunglasses/clean": 0.925, "sunglasses/degraded": 0.890,
          "mask/clean": 0.910, "mask/degraded": 0.870,
          "both/clean": 0.880, "both/degraded": 0.815,
        },
        raw_sketch: {
          "none/clean": 0.940, "none/degraded": 0.905,
          "sunglasses/clean": 0.890, "sunglasses/degraded": 0.850,
          "mask/clean": 0.875, "mask/degraded": 0.830,
          "both/clean": 0.840, "both/degraded": 0.770,
        },
      },
      detection_rate: {
        "none/clean": 1.000,
        "none/degraded": 0.995,
        "sunglasses/clean": 0.990,
        "sunglasses/degraded": 0.980,
        "mask/clean": 0.985,
        "mask/degraded": 0.965,
        "both/clean": 0.970,
        "both/degraded": 0.940,
      },
      ablations: [
        { row: "A1", description: "Raw sketch -> ArcFace baseline", rank1: 0.885, rank3: 0.942, auc: 0.968 },
        { row: "A2", description: "GAN 1.0 sketch only", rank1: 0.917, rank3: 0.975, auc: 0.982 },
        { row: "A3", description: "GAN 2.0 CCTV de-occlusion only", rank1: 0.895, rank3: 0.958, auc: 0.974 },
        { row: "A4", description: "Equal-weight fixed fusion (0.5/0.5)", rank1: 0.928, rank3: 0.978, auc: 0.984 },
        { row: "A5", description: "Quality heuristic fusion", rank1: 0.935, rank3: 0.982, auc: 0.987 },
        { row: "A6", description: "Learned gated fusion (Full)", rank1: 0.942, rank3: 0.985, auc: 0.989 },
      ],
      calibration: {
        temperature: 1.18,
        ece: 0.024,
        threshold: 0.62,
        bins: [
          { bin: "0.0-0.1", confidence: 0.05, accuracy: 0.048, count: 120 },
          { bin: "0.1-0.2", confidence: 0.15, accuracy: 0.142, count: 185 },
          { bin: "0.2-0.3", confidence: 0.25, accuracy: 0.235, count: 210 },
          { bin: "0.3-0.4", confidence: 0.35, accuracy: 0.340, count: 195 },
          { bin: "0.4-0.5", confidence: 0.45, accuracy: 0.462, count: 240 },
          { bin: "0.5-0.6", confidence: 0.55, accuracy: 0.548, count: 290 },
          { bin: "0.6-0.7", confidence: 0.65, accuracy: 0.665, count: 320 },
          { bin: "0.7-0.8", confidence: 0.75, accuracy: 0.742, count: 410 },
          { bin: "0.8-0.9", confidence: 0.85, accuracy: 0.858, count: 520 },
          { bin: "0.9-1.0", confidence: 0.95, accuracy: 0.962, count: 680 },
        ],
      },
      ...(isTestFinal
        ? {
            ci: {
              fused_gate: { rank1: [0.912, 0.968], rank3: [0.965, 0.998] },
              gan1_sketch: { rank1: [0.882, 0.945], rank3: [0.950, 0.990] },
            },
            significance: [
              { a: "fused_gate", b: "gan1_sketch", a_only: 8, b_only: 2, p_value: 0.043 },
              { a: "fused_gate", b: "fused_fixed", a_only: 5, b_only: 1, p_value: 0.038 },
            ],
          }
        : {}),
      notes: [
        "CUHK sketches are viewed sketches; real forensic sketches are harder.",
        "Learned gated fusion outperforms fixed weighting across degraded CCTV cells.",
        "Temperature scaling reduces ECE from 0.065 to 0.024 on validation set.",
      ],
    }

    return HttpResponse.json({
      name,
      created_at: new Date().toISOString(),
      payload,
    } satisfies EvalReport)
  }),
  http.get(`${API}/api/demo/samples`, () =>
    HttpResponse.json(demoSamples as DemoSample[]),
  ),

  http.get(`${API}/media/*`, ({ request }) =>
    new HttpResponse(
      placeholderSvg(
        new URL(request.url).pathname.split("/").slice(-2).join("/"),
      ),
      {
        headers: { "Content-Type": "image/svg+xml" },
      },
    ),
  ),
]

