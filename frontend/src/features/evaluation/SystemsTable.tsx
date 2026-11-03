import { useState, useMemo } from "react"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Badge } from "@/components/ui/badge"
import { ArrowUpDown, CheckCircle } from "lucide-react"

interface SystemRow {
  system: string
  rank1: number
  rank3: number
  rank5: number
  mrr: number
  auc: number
  ap: number
  eer: number
  tarFar1: number
  f1: number
  precision: number
  recall: number
  balancedAcc: number
  raw: Record<string, unknown>
}

interface SystemsTableProps {
  systems: Record<string, Record<string, unknown>>
  ci?: Record<string, { rank1?: [number, number]; rank3?: [number, number] }>
  significance?: {
    a: string
    b: string
    a_only: number
    b_only: number
    p_value: number
  }[]
}

type SortField = keyof Omit<SystemRow, "raw">

export function SystemsTable({
  systems,
  ci,
  significance,
}: SystemsTableProps) {
  const [sortCol, setSortCol] = useState<SortField>("rank1")
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc")

  const rows = useMemo<SystemRow[]>(() => {
    return Object.entries(systems).map(([system, data]) => ({
      system,
      rank1: Number(data.rank1 ?? 0),
      rank3: Number(data.rank3 ?? 0),
      rank5: Number(data.rank5 ?? 0),
      mrr: Number(data.mrr ?? 0),
      auc: Number(data.auc ?? 0),
      ap: Number(data.ap ?? 0),
      eer: Number(data.eer ?? 0),
      tarFar1: Number(data["tar@far0.01"] ?? 0),
      f1: Number(data.f1 ?? 0),
      precision: Number(data.precision ?? 0),
      recall: Number(data.recall ?? 0),
      balancedAcc: Number(data.balanced_accuracy ?? 0),
      raw: data,
    }))
  }, [systems])

  // Determine best (optimal) value for each numeric column
  const bestValues = useMemo(() => {
    const bests: Partial<Record<SortField, number>> = {}
    const fields: SortField[] = [
      "rank1",
      "rank3",
      "rank5",
      "mrr",
      "auc",
      "ap",
      "eer",
      "tarFar1",
      "f1",
      "precision",
      "recall",
      "balancedAcc",
    ]

    fields.forEach((f) => {
      const values = rows.map((r) => r[f] as number)
      if (values.length > 0) {
        // EER lower is better; all others higher is better
        bests[f] = f === "eer" ? Math.min(...values) : Math.max(...values)
      }
    })

    return bests
  }, [rows])

  const sortedRows = useMemo(() => {
    return [...rows].sort((a, b) => {
      const valA = a[sortCol]
      const valB = b[sortCol]
      if (typeof valA === "string" && typeof valB === "string") {
        return sortDir === "asc"
          ? valA.localeCompare(valB)
          : valB.localeCompare(valA)
      }
      return sortDir === "asc"
        ? (valA as number) - (valB as number)
        : (valB as number) - (valA as number)
    })
  }, [rows, sortCol, sortDir])

  const handleSort = (col: SortField) => {
    if (sortCol === col) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"))
    } else {
      setSortCol(col)
      setSortDir(col === "eer" ? "asc" : "desc")
    }
  }

  const formatWithCi = (
    system: string,
    val: number,
    metric: "rank1" | "rank3"
  ) => {
    const interval = ci?.[system]?.[metric]
    if (interval && interval.length === 2) {
      return (
        <span className="inline-flex items-baseline gap-1">
          <span>{val.toFixed(2)}</span>
          <span className="text-[10px] text-muted-foreground font-normal">
            [{interval[0].toFixed(2)}, {interval[1].toFixed(2)}]
          </span>
        </span>
      )
    }
    return val.toFixed(3)
  }

  const columns: { key: SortField; label: string; tooltip?: string }[] = [
    { key: "system", label: "System" },
    { key: "rank1", label: "Rank-1", tooltip: "Identification Top-1 accuracy" },
    { key: "rank3", label: "Rank-3", tooltip: "Identification Top-3 accuracy" },
    { key: "rank5", label: "Rank-5" },
    { key: "mrr", label: "MRR", tooltip: "Mean Reciprocal Rank" },
    { key: "auc", label: "AUC", tooltip: "Area under ROC curve" },
    { key: "ap", label: "AP", tooltip: "Average Precision" },
    { key: "eer", label: "EER", tooltip: "Equal Error Rate (lower is better)" },
    { key: "tarFar1", label: "TAR@1%", tooltip: "True Accept Rate @ 1% False Accept" },
    { key: "f1", label: "F1" },
    { key: "precision", label: "Prec." },
    { key: "recall", label: "Rec." },
    { key: "balancedAcc", label: "Bal. Acc" },
  ]

  return (
    <div className="flex flex-col gap-3">
      <div className="rounded-lg border border-border bg-card overflow-x-auto shadow-xs">
        <Table>
          <TableHeader>
            <TableRow className="bg-muted/30 hover:bg-muted/30">
              {columns.map((col) => (
                <TableHead
                  key={col.key}
                  onClick={() => handleSort(col.key)}
                  className="cursor-pointer select-none text-[11px] font-semibold uppercase tracking-wider text-muted-foreground whitespace-nowrap hover:text-foreground transition-colors py-2.5 px-3"
                  title={col.tooltip}
                >
                  <div className="flex items-center gap-1">
                    <span>{col.label}</span>
                    <ArrowUpDown
                      className={`h-3 w-3 ${
                        sortCol === col.key
                          ? "text-primary opacity-100"
                          : "opacity-30"
                      }`}
                    />
                  </div>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {sortedRows.map((r) => (
              <TableRow
                key={r.system}
                className="hover:bg-muted/20 font-mono text-xs transition-colors"
              >
                <TableCell className="font-medium text-foreground py-2 px-3 whitespace-nowrap">
                  <span className="font-semibold">{r.system}</span>
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.rank1 === bestValues.rank1
                      ? "font-bold text-foreground bg-primary/5"
                      : "text-muted-foreground"
                  }`}
                >
                  {formatWithCi(r.system, r.rank1, "rank1")}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.rank3 === bestValues.rank3
                      ? "font-bold text-foreground bg-primary/5"
                      : "text-muted-foreground"
                  }`}
                >
                  {formatWithCi(r.system, r.rank3, "rank3")}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.rank5 === bestValues.rank5
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.rank5.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.mrr === bestValues.mrr
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.mrr.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.auc === bestValues.auc
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.auc.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.ap === bestValues.ap
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.ap.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.eer === bestValues.eer
                      ? "font-bold text-foreground text-emerald-500"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.eer.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.tarFar1 === bestValues.tarFar1
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.tarFar1.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.f1 === bestValues.f1
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.f1.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.precision === bestValues.precision
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.precision.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.recall === bestValues.recall
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.recall.toFixed(3)}
                </TableCell>

                <TableCell
                  className={`py-2 px-3 whitespace-nowrap ${
                    r.balancedAcc === bestValues.balancedAcc
                      ? "font-bold text-foreground"
                      : "text-muted-foreground"
                  }`}
                >
                  {r.balancedAcc.toFixed(3)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>

      {/* Statistical Significance Section */}
      {significance && significance.length > 0 && (
        <div className="rounded-md border border-border/70 bg-card/60 p-3 flex flex-col gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
            <CheckCircle className="h-4 w-4 text-primary" />
            <span>Pairwise Hypothesis Testing (Exact McNemar Test)</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
            {significance.map((item, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between p-2 rounded bg-muted/30 border border-border/40 font-mono text-[11px]"
              >
                <div>
                  <strong className="text-foreground">{item.a}</strong> vs{" "}
                  <span className="text-muted-foreground">{item.b}</span>
                  <div className="text-[10px] text-muted-foreground">
                    discordant: {item.a}-only: {item.a_only}, {item.b}-only:{" "}
                    {item.b_only}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <Badge
                    variant={item.p_value < 0.05 ? "default" : "secondary"}
                    className="text-[10px]"
                  >
                    p = {item.p_value.toFixed(3)}
                  </Badge>
                  {item.p_value < 0.05 && (
                    <span className="text-emerald-500 text-[10px] font-semibold">
                      p &lt; 0.05
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
