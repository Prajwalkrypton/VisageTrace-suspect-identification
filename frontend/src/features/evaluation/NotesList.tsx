import { Info } from "lucide-react"

interface NotesListProps {
  notes?: string[]
}

export function NotesList({ notes }: NotesListProps) {
  if (!notes || notes.length === 0) {
    return null
  }

  return (
    <div className="rounded-lg border border-border bg-card/60 p-4 flex flex-col gap-2.5">
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-foreground">
        <Info className="h-4 w-4 text-primary" />
        <span>Evaluation Protocols & Methodological Notes</span>
      </div>
      <ul className="space-y-1.5 text-xs text-muted-foreground list-disc pl-5">
        {notes.map((note, idx) => (
          <li key={idx} className="leading-relaxed">
            {note}
          </li>
        ))}
      </ul>
    </div>
  )
}

