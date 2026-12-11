/**
 * Animated SVG of the VisageTrace pipeline, mirroring the project architecture sketch:
 * two GAN lanes (sketch + CCTV) -> gated fusion -> pgvector similarity search over the 188-face
 * gallery -> top 3, with a feedback loop. Flowing dashes convey direction; nodes pulse in on reveal.
 */
import { motion } from "motion/react";

const EASE = [0.2, 0.8, 0.2, 1] as [number, number, number, number];
const ROSE = "#f43f5e";
const EMERALD = "#10b981";
const BLUE = "#3b82f6";
const SLATE = "#64748b";

function Node({
  x, y, w, h, title, subtitle, accent, delay = 0,
}: {
  x: number; y: number; w: number; h: number;
  title: string; subtitle?: string; accent: string; delay?: number;
}) {
  return (
    <motion.g
      initial={{ opacity: 0, scale: 0.9 }}
      whileInView={{ opacity: 1, scale: 1 }}
      viewport={{ once: true }}
      transition={{ duration: 0.4, delay, ease: EASE }}
    >
      <rect
        x={x} y={y} width={w} height={h} rx={10}
        fill="var(--card)" stroke={accent} strokeWidth={1.5}
        style={{ filter: `drop-shadow(0 2px 8px ${accent}22)` }}
      />
      <text x={x + w / 2} y={y + h / 2 - (subtitle ? 6 : 0)} textAnchor="middle"
        fontSize="15" fontWeight={600} fill="var(--foreground)">{title}</text>
      {subtitle && (
        <text x={x + w / 2} y={y + h / 2 + 14} textAnchor="middle"
          fontSize="11" fill="var(--muted-foreground)">{subtitle}</text>
      )}
    </motion.g>
  );
}

function Flow({ d, color, dur = 1.4, dash = "7 7", width = 2 }: { d: string; color: string; dur?: number; dash?: string; width?: number }) {
  return (
    <path d={d} fill="none" stroke={color} strokeWidth={width} strokeDasharray={dash}
      markerEnd="url(#arrow)" className="vt-flow" style={{ ["--vt-dur" as string]: `${dur}s`, color }} />
  );
}

export function ArchitectureDiagram() {
  return (
    <div className="w-full overflow-x-auto rounded-xl border border-border bg-gradient-to-b from-muted/30 to-background p-2">
      <style>{`
        @keyframes vtDash { to { stroke-dashoffset: -28; } }
        .vt-flow { animation: vtDash var(--vt-dur) linear infinite; }
        @media (prefers-reduced-motion: reduce) { .vt-flow { animation: none; } }
      `}</style>
      <svg viewBox="0 0 1280 560" className="w-full min-w-[920px]" role="img"
        aria-label="VisageTrace architecture: sketch and CCTV GAN lanes feed a gated fusion and pgvector search returning the top 3 matches">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="currentColor" />
          </marker>
          <linearGradient id="dbGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={BLUE} stopOpacity="0.9" />
            <stop offset="100%" stopColor={BLUE} stopOpacity="0.5" />
          </linearGradient>
        </defs>

        {/* lane backgrounds */}
        <rect x={24} y={40} width={560} height={190} rx={16} fill={ROSE} fillOpacity={0.05} stroke={ROSE} strokeOpacity={0.4} strokeDasharray="6 6" />
        <rect x={24} y={320} width={560} height={190} rx={16} fill={EMERALD} fillOpacity={0.05} stroke={EMERALD} strokeOpacity={0.4} strokeDasharray="6 6" />
        <rect x={880} y={60} width={360} height={430} rx={16} fill={BLUE} fillOpacity={0.05} stroke={BLUE} strokeOpacity={0.4} strokeDasharray="6 6" />
        <text x={60} y={30} fontSize="13" fontWeight={700} fill={ROSE} letterSpacing="1">SKETCH LANE · GAN 1.0</text>
        <text x={60} y={310} fontSize="13" fontWeight={700} fill={EMERALD} letterSpacing="1">CCTV LANE · GAN 2.0</text>
        <text x={915} y={50} fontSize="13" fontWeight={700} fill={BLUE} letterSpacing="1">GALLERY · 188 IDENTITIES</text>

        {/* sketch lane nodes */}
        <Node x={60} y={95} w={170} h={80} title="Forensic Sketch" subtitle="investigator input" accent={ROSE} delay={0.05} />
        <Node x={330} y={95} w={170} h={80} title="GAN 1.0" subtitle="U-Net + self-attn" accent={ROSE} delay={0.15} />
        <g color={SLATE}><Flow d="M230,135 L330,135" color={ROSE} /></g>

        {/* cctv lane nodes */}
        <Node x={60} y={375} w={170} h={80} title="CCTV Capture" subtitle="blurred · occluded" accent={EMERALD} delay={0.05} />
        <Node x={330} y={375} w={170} h={80} title="GAN 2.0" subtitle="gated + mask head" accent={EMERALD} delay={0.15} />
        <g color={SLATE}><Flow d="M230,415 L330,415" color={EMERALD} /></g>

        {/* lane outputs -> fusion */}
        <text x={520} y={112} fontSize="12" fill={ROSE} fontWeight={600}>i₁ t₁</text>
        <text x={520} y={392} fontSize="12" fill={EMERALD} fontWeight={600}>i₂ t₂</text>
        <Flow d="M500,125 C590,140 600,240 660,270" color={ROSE} />
        <Flow d="M500,425 C590,410 600,310 660,290" color={EMERALD} />

        {/* fusion node */}
        <Node x={660} y={245} w={150} h={70} title="Gated Fusion" subtitle="per-dim gate" accent={SLATE} delay={0.3} />
        <text x={830} y={272} fontSize="12" fill={SLATE} fontWeight={600}>i t</text>
        <Flow d="M810,280 C845,280 860,275 940,270" color={SLATE} />

        {/* search box internals */}
        {/* db cylinder */}
        <motion.g initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }} transition={{ delay: 0.4 }}>
          <ellipse cx={1030} cy={200} rx={52} ry={16} fill="url(#dbGrad)" stroke={BLUE} />
          <rect x={978} y={200} width={104} height={90} fill="url(#dbGrad)" stroke="none" />
          <ellipse cx={1030} cy={290} rx={52} ry={16} fill={BLUE} fillOpacity={0.6} stroke={BLUE} />
          <line x1={978} y1={200} x2={978} y2={290} stroke={BLUE} />
          <line x1={1082} y1={200} x2={1082} y2={290} stroke={BLUE} />
          <circle cx={1030} cy={222} r={3} fill="#fff" /><circle cx={1030} cy={244} r={3} fill="#fff" /><circle cx={1030} cy={266} r={3} fill="#fff" />
          <text x={1030} y={330} textAnchor="middle" fontSize="12" fill="var(--muted-foreground)">pgvector · cosine index</text>
          <text x={1030} y={348} textAnchor="middle" fontSize="11" fill="var(--muted-foreground)">I₁ I₂ I₃ …</text>
        </motion.g>
        <text x={915} y={200} fontSize="12" fill="var(--muted-foreground)">similarity →</text>

        {/* top 3 */}
        <Node x={1095} y={175} w={110} h={64} title="Top 3" subtitle="calibrated P" accent={BLUE} delay={0.5} />
        <Flow d="M1082,230 C1090,230 1090,210 1095,207" color={BLUE} />

        {/* feedback loop */}
        <motion.g initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }} transition={{ delay: 0.6 }}>
          <path d="M900,470 C620,540 360,540 300,470 M300,470 C280,300 300,210 330,180"
            fill="none" stroke={BLUE} strokeWidth={1.6} strokeDasharray="4 6" opacity={0.7} markerEnd="url(#arrow)" color={BLUE} />
          <text x={560} y={548} fontSize="12" fill={BLUE} fontWeight={600}>analyst feedback → re-rank</text>
        </motion.g>
      </svg>
    </div>
  );
}
