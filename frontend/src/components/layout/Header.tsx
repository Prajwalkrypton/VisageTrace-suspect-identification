import { useLocation } from "react-router-dom"
import { SidebarTrigger } from "@/components/ui/sidebar"
import { Separator } from "@/components/ui/separator"
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb"
import { StatusChips } from "./StatusChips"

const routeTitles: Record<string, string> = {
  "/investigate": "Investigate",
  "/history": "History",
  "/gallery": "Gallery",
  "/training": "Training",
  "/evaluation": "Evaluation",
  "/system": "System",
}

export function Header() {
  const location = useLocation()
  const path = location.pathname
  const title =
    routeTitles[path] ||
    (path.startsWith("/queries/")
      ? "Query Detail"
      : path.startsWith("/training/")
        ? "Run Detail"
        : path.startsWith("/evaluation/")
          ? "Evaluation Detail"
          : "Investigate")

  return (
    <header className="h-14 border-b border-border bg-background px-4 flex items-center justify-between shrink-0">
      <div className="flex items-center gap-3">
        <SidebarTrigger className="-ml-1" />
        <Separator orientation="vertical" className="mr-2 h-4" />
        <Breadcrumb>
          <BreadcrumbList>
            <BreadcrumbItem>
              <BreadcrumbLink href="/investigate" className="text-xs">
                VisageTrace
              </BreadcrumbLink>
            </BreadcrumbItem>
            <BreadcrumbSeparator />
            <BreadcrumbItem>
              <BreadcrumbPage className="text-xs font-medium text-foreground">
                {title}
              </BreadcrumbPage>
            </BreadcrumbItem>
          </BreadcrumbList>
        </Breadcrumb>
      </div>

      <StatusChips />
    </header>
  )
}

