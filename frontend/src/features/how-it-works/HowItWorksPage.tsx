import { motion } from "motion/react";
import { Link } from "react-router-dom";
import {
  ArrowRight, Sparkles, ScanFace, Camera, GitMerge, Database,
  LineChart, Layers, ShieldCheck, Activity, Target,
} from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Separator } from "@/components/ui/separator";
import { mediaUrl } from "@/api/client";
import { ArchitectureDiagram } from "./ArchitectureDiagram";

const GAN1 = "20261102-0110_M2_finetune_resume";
const GAN1_FT = "20261102-0029_M2_finetune";
const GAN2 = "20261103-0255_M3_fix";
const plot = (run: string, name: string) => mediaUrl(`/media/runs/${run}/plots/${name}`);
const sample = (run: string, name: string) => mediaUrl(`/media/runs/${run}/samples/${name}`);
const report = (dir: string, name: string) => mediaUrl(`/media/reports/${dir}/${name}`);

const EASE = [0.2, 0.8, 0.2, 1] as [number, number, number, number];
const fade = {
  hidden: { opacity: 0, y: 16 },
  visible: (i = 0) => ({ opacity: 1, y: 0, transition: { duration: 0.4, delay: i * 0.05, ease: EASE } }),
};

function Section({ id, icon: Icon, eyebrow, title, blurb, children }: {
  id: string; icon: React.ElementType; eyebrow: string; title: string; blurb?: string; children: React.ReactNode;
}) {
  return (
    <motion.section id={id} className="scroll-mt-20"
      initial="hidden" whileInView="visible" viewport={{ once: true, margin: "-80px" }} variants={fade}>
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-primary">
        <Icon className="h-4 w-4" /> {eyebrow}
      </div>
      <h2 className="mt-2 text-2xl font-semibold tracking-tight text-foreground">{title}</h2>
      {blurb && <p className="mt-2 max-w-3xl text-sm leading-relaxed text-muted-foreground">{blurb}</p>}
      <div className="mt-6">{children}</div>
    </motion.section>
  );
}

function Figure({ src, caption, tall }: { src: string; caption: string; tall?: boolean }) {
  return (
    <figure className="group overflow-hidden rounded-lg border border-border bg-card transition-colors hover:border-primary/50">
      <div className={`flex items-center justify-center overflow-hidden bg-background ${tall ? "h-72" : "h-56"}`}>
        <img src={src} alt={caption} loading="lazy"
          className="h-full w-full object-contain transition-transform duration-500 group-hover:scale-[1.03]" />
      </div>
      <figcaption className="border-t border-border px-3 py-2 text-xs text-muted-foreground">{caption}</figcaption>
    </figure>
  );
}

function StripFigure({ src, caption }: { src: string; caption: string }) {
  return (
    <figure className="overflow-hidden rounded-lg border border-border bg-card">
      <div className="max-h-[460px] overflow-y-auto bg-background">
        <img src={src} alt={caption} loading="lazy" className="w-full" />
      </div>
      <figcaption className="border-t border-border px-3 py-2 text-xs text-muted-foreground">{caption}</figcaption>
    </figure>
  );
}

const OCCLUSION = [
  { file: "c1_none_clean.png", occ: "No occlusion", deg: "Clean" },
  { file: "c2_none_degraded.png", occ: "No occlusion", deg: "Degraded" },
  { file: "c3_mask_clean.png", occ: "Face mask", deg: "Clean" },
  { file: "c4_mask_degraded.png", occ: "Face mask", deg: "Degraded" },
  { file: "c5_glasses_clean.png", occ: "Sunglasses", deg: "Clean" },
  { file: "c6_glasses_degraded.png", occ: "Sunglasses", deg: "Degraded" },
  { file: "c7_both_clean.png", occ: "Mask + glasses", deg: "Clean" },
  { file: "c8_both_degraded.png", occ: "Mask + glasses", deg: "Degraded" },
];

export function HowItWorksPage() {
  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-6xl px-6 pb-24">
        <PageHeader title="How It Works"
          description="The full VisageTrace pipeline — from a forensic sketch and a degraded CCTV frame to a ranked, calibrated suspect list." />

        {/* Hero */}
        <motion.div initial="hidden" animate="visible" variants={fade}
          className="mt-4 overflow-hidden rounded-2xl border border-border bg-gradient-to-br from-primary/10 via-card to-card p-8">
          <div className="flex flex-wrap items-center gap-2">
            {[
              { icon: ScanFace, label: "Dual-GAN reconstruction" },
              { icon: GitMerge, label: "Learned per-dimension fusion" },
              { icon: Database, label: "pgvector · 188 identities" },
              { icon: ShieldCheck, label: "Calibrated probability + threshold" },
            ].map(({ icon: Icon, label }) => (
              <Badge key={label} variant="outline" className="gap-1.5 border-primary/30 bg-primary/5 py-1 text-xs">
                <Icon className="h-3.5 w-3.5 text-primary" /> {label}
              </Badge>
            ))}
          </div>
          <h1 className="mt-5 max-w-3xl text-3xl font-semibold leading-tight tracking-tight text-foreground">
            Fuse a GAN-reconstructed sketch with a GAN-restored CCTV frame to beat either alone —
            especially under masks, sunglasses, blur and darkness.
          </h1>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button asChild><Link to="/investigate">Try it now <ArrowRight className="ml-1.5 h-4 w-4" /></Link></Button>
            <Button variant="outline" asChild><Link to="/training">See training runs</Link></Button>
          </div>
        </motion.div>

        <div className="mt-14 space-y-16">
          {/* Architecture */}
          <Section id="architecture" icon={Sparkles} eyebrow="The flow"
            title="One picture, end to end"
            blurb="A forensic sketch runs through GAN 1.0; a CCTV frame runs through GAN 2.0. Each lane yields an identity embedding; a learned gate fuses them into a single vector, which a pgvector cosine index matches against the gallery to return the three most likely people with calibrated probabilities. Analyst feedback re-ranks the list.">
            <ArchitectureDiagram />
          </Section>

          {/* Two lanes with progress gifs */}
          <Section id="lanes" icon={Layers} eyebrow="Two lanes, trained"
            title="What each GAN learns"
            blurb="Live training animations (EMA generator, every 5 epochs). GAN 1.0 turns a line sketch into a photo-like face; GAN 2.0 removes occlusion and restores a degraded CCTV crop while predicting the occlusion mask.">
            <div className="grid gap-5 md:grid-cols-2">
              <Card className="overflow-hidden border-rose-500/30">
                <CardContent className="p-0">
                  <div className="flex items-center gap-2 border-b border-border bg-rose-500/5 px-4 py-3">
                    <ScanFace className="h-4 w-4 text-rose-500" />
                    <span className="text-sm font-semibold">GAN 1.0 — Sketch → Photo</span>
                    <Badge variant="outline" className="ml-auto text-[10px]">39.5M params</Badge>
                  </div>
                  <div className="max-h-[420px] overflow-y-auto bg-background">
                    <img src={plot(GAN1, "progress.gif")} alt="GAN 1.0 training progression" className="w-full" />
                  </div>
                  <p className="px-4 py-2 text-xs text-muted-foreground">Input sketch · reconstruction · target photo, across epochs.</p>
                </CardContent>
              </Card>
              <Card className="overflow-hidden border-emerald-500/30">
                <CardContent className="p-0">
                  <div className="flex items-center gap-2 border-b border-border bg-emerald-500/5 px-4 py-3">
                    <Camera className="h-4 w-4 text-emerald-500" />
                    <span className="text-sm font-semibold">GAN 2.0 — De-occlude + Restore</span>
                    <Badge variant="outline" className="ml-auto text-[10px]">64.4M params</Badge>
                  </div>
                  <div className="max-h-[420px] overflow-y-auto bg-background">
                    <img src={plot(GAN2, "progress.gif")} alt="GAN 2.0 training progression" className="w-full" />
                  </div>
                  <p className="px-4 py-2 text-xs text-muted-foreground">Occluded, degraded input · restored face · mask prediction.</p>
                </CardContent>
              </Card>
            </div>
          </Section>

          {/* CCTV conditions */}
          <Section id="conditions" icon={Camera} eyebrow="The hard part"
            title="Eight CCTV conditions"
            blurb="Synthetic CCTV spans every combination of occlusion (none · mask · sunglasses · both) and quality (clean · degraded). The same identity is shown below — the system must still find them in the worst case (mask + glasses + degraded).">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {OCCLUSION.map((c, i) => (
                <motion.figure key={c.file} custom={i} variants={fade} initial="hidden" whileInView="visible" viewport={{ once: true }}
                  className={`overflow-hidden rounded-lg border bg-card ${c.deg === "Degraded" ? "border-amber-500/40" : "border-border"}`}>
                  <img src={`/showcase/${c.file}`} alt={`${c.occ}, ${c.deg}`} loading="lazy"
                    className="aspect-square w-full object-cover" />
                  <figcaption className="flex items-center justify-between px-2.5 py-2">
                    <span className="text-xs font-medium text-foreground">{c.occ}</span>
                    <Badge variant={c.deg === "Degraded" ? "destructive" : "secondary"} className="text-[10px]">{c.deg}</Badge>
                  </figcaption>
                </motion.figure>
              ))}
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-4 rounded-lg border border-border bg-muted/30 p-4">
              <div className="flex items-center gap-3">
                <img src="/showcase/sketch.png" alt="Forensic sketch" className="h-16 w-16 rounded border border-border object-cover" />
                <ArrowRight className="h-4 w-4 text-muted-foreground" />
                <img src="/showcase/photo.png" alt="Gallery photo" className="h-16 w-16 rounded border border-primary/40 object-cover" />
              </div>
              <p className="text-sm text-muted-foreground">The forensic sketch (left) and the gallery photo (right) for the same person shown in the grid above.</p>
            </div>
          </Section>

          {/* Reconstruction samples */}
          <Section id="samples" icon={Activity} eyebrow="Real outputs"
            title="Reconstruction, epoch by epoch"
            blurb="Validation sample grids pulled straight from the training runs — top rows are inputs, middle the generator output, bottom the target.">
            <Tabs defaultValue="gan1">
              <TabsList>
                <TabsTrigger value="gan1">GAN 1.0 samples</TabsTrigger>
                <TabsTrigger value="gan2">GAN 2.0 samples</TabsTrigger>
              </TabsList>
              <TabsContent value="gan1" className="mt-4">
                <div className="grid gap-4 sm:grid-cols-3">
                  <StripFigure src={plot(GAN1_FT, "progress.gif")} caption="GAN 1.0 fine-tune — animated sketch │ generated │ target" />
                  <StripFigure src={sample(GAN1, "epoch_0089.png")} caption="GAN 1.0 — epoch 89" />
                  <StripFigure src={sample(GAN1, "epoch_0134.png")} caption="GAN 1.0 — epoch 134 (sharper identity)" />
                </div>
              </TabsContent>
              <TabsContent value="gan2" className="mt-4">
                <div className="grid gap-4 sm:grid-cols-2">
                  <StripFigure src={sample(GAN2, "epoch_0004.png")} caption="GAN 2.0 — epoch 4 (early)" />
                  <StripFigure src={sample(GAN2, "epoch_0039.png")} caption="GAN 2.0 — epoch 39 (mask removed, restored)" />
                </div>
              </TabsContent>
            </Tabs>
          </Section>

          {/* Training signals */}
          <Section id="training" icon={LineChart} eyebrow="Under the hood"
            title="Training signals that matter"
            blurb="Every run logs the adversarial game and the identity objective. The discriminator loss shows the min-max balance; identity cosine and rank (train vs val) show the recognizer is actually learning the person — not memorising.">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <Figure src={plot(GAN1, "loss_discriminator.png")} caption="GAN 1.0 — discriminator loss (LSGAN)" />
              <Figure src={plot(GAN1, "loss_generator.png")} caption="GAN 1.0 — generator loss (adv + L1 + VGG + id)" />
              <Figure src={plot(GAN1, "identity_cosine.png")} caption="GAN 1.0 — identity cosine ↑" />
              <Figure src={plot(GAN1, "rank_train_vs_val.png")} caption="GAN 1.0 — rank-1 train vs val (gap < 0.35)" />
              <Figure src={plot(GAN2, "loss_discriminator.png")} caption="GAN 2.0 — discriminator loss" />
              <Figure src={plot(GAN2, "mask_head.png")} caption="GAN 2.0 — occlusion mask metrics (IoU/Dice)" />
            </div>
          </Section>

          {/* Accuracy + evaluation */}
          <Section id="accuracy" icon={Target} eyebrow="Does it work?"
            title="Accuracy &amp; evaluation"
            blurb="Identification and verification measured on held-out validation identities. CMC shows rank-k identification accuracy; ROC shows the verification trade-off; the train-vs-val rank-1 gap stays small, and the score histogram shows genuine vs impostor separation at the operating threshold.">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <Figure src={plot(GAN1, "cmc_latest.png")} caption="GAN 1.0 — CMC (rank-k accuracy)" />
              <Figure src={plot(GAN1, "roc_latest.png")} caption="GAN 1.0 — ROC (AUC)" />
              <Figure src={plot(GAN1, "rank_train_vs_val.png")} caption="GAN 1.0 — rank-1 accuracy: train vs val" />
              <Figure src={plot(GAN2, "cmc_latest.png")} caption="GAN 2.0 — CMC (rank-k accuracy)" />
              <Figure src={plot(GAN2, "verification.png")} caption="GAN 2.0 — verification (TAR @ FAR)" />
              <Figure src={plot(GAN2, "score_hist_latest.png")} caption="GAN 2.0 — genuine vs impostor scores" />
            </div>
          </Section>

          {/* Fusion + results */}
          <Section id="fusion" icon={GitMerge} eyebrow="The payoff"
            title="Fusion beats either branch"
            blurb="A learned per-dimension gate combines the sketch and CCTV embeddings. It ships only when it beats the best parameter-free fusion on validation — which it does, especially on the hardest 'both / degraded' cells.">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <Figure src={report("fusion", "fusion_methods_rank1.png")} caption="Rank-1 by fusion method" />
              <Figure src={report("fusion", "fusion_per_cell.png")} caption="Per-cell rank-1 (occlusion × quality)" />
              <Figure src={report("fusion", "gate_by_cell.png")} caption="Learned gate vs baselines, per cell" />
              <Figure src={report("gan_cctv", "per_cell_rank1.png")} caption="GAN 2.0 — per-cell rank-1" />
              <Figure src={report("fusion", "fusion_cmc.png")} caption="CMC curve — fused vs branches" />
              <Figure src={report("fusion", "fusion_roc.png")} caption="ROC — verification performance" />
            </div>
          </Section>

          <Separator />
          <div className="rounded-2xl border border-border bg-gradient-to-br from-primary/10 to-card p-8 text-center">
            <h3 className="text-xl font-semibold text-foreground">See it run on a real case</h3>
            <p className="mx-auto mt-2 max-w-xl text-sm text-muted-foreground">
              Upload a sketch and a CCTV frame, or pick a demo case, and watch all seven stages animate into a ranked match list.
            </p>
            <Button asChild className="mt-5"><Link to="/investigate">Open Investigate <ArrowRight className="ml-1.5 h-4 w-4" /></Link></Button>
          </div>
        </div>
      </div>
    </div>
  );
}
