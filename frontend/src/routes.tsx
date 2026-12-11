import { lazy, Suspense } from "react"
import { createBrowserRouter, Navigate, Outlet } from "react-router-dom"
import { SidebarProvider, SidebarInset } from "@/components/ui/sidebar"
import { Toaster } from "@/components/ui/sonner"
import { AppSidebar } from "@/components/layout/AppSidebar"
import { Header } from "@/components/layout/Header"
import { MockBanner } from "@/components/layout/MockBanner"
import { InvestigatePage } from "@/features/investigate/InvestigatePage"
import { HowItWorksPage } from "@/features/how-it-works/HowItWorksPage"
import { HistoryPage } from "@/features/history/HistoryPage"
import { QueryDetailPage } from "@/features/history/QueryDetailPage"
import { GalleryPage } from "@/features/gallery/GalleryPage"
import { SystemPage } from "@/features/system/SystemPage"
import { Skeleton } from "@/components/ui/skeleton"

// Route-level code splitting for heavy telemetry and evaluation dashboards per spec
const TrainingPage = lazy(() =>
  import("@/features/training/TrainingPage").then((m) => ({
    default: m.TrainingPage,
  }))
)
const RunDetailPage = lazy(() =>
  import("@/features/training/RunDetailPage").then((m) => ({
    default: m.RunDetailPage,
  }))
)
const EvaluationPage = lazy(() =>
  import("@/features/evaluation/EvaluationPage").then((m) => ({
    default: m.EvaluationPage,
  }))
)

function RouteSuspenseFallback() {
  return (
    <div className="flex flex-col gap-6 p-4">
      <Skeleton className="h-10 w-48" />
      <Skeleton className="h-28 w-full" />
      <Skeleton className="h-80 w-full" />
    </div>
  )
}

export function AppLayout() {
  return (
    <SidebarProvider defaultOpen>
      <div className="flex min-h-screen w-full bg-background text-foreground">
        <AppSidebar />
        <SidebarInset className="flex flex-col flex-1 min-w-0 bg-background">
          <MockBanner />
          <Header />
          <main className="flex-1 p-6 overflow-y-auto bg-background">
            <Suspense fallback={<RouteSuspenseFallback />}>
              <Outlet />
            </Suspense>
          </main>
        </SidebarInset>
      </div>
      <Toaster />
    </SidebarProvider>
  )
}

export const router = createBrowserRouter([
  {
    path: "/",
    element: <AppLayout />,
    children: [
      { index: true, element: <Navigate to="/investigate" replace /> },
      { path: "investigate", element: <InvestigatePage /> },
      { path: "how-it-works", element: <HowItWorksPage /> },
      { path: "queries/:id", element: <QueryDetailPage /> },
      { path: "history", element: <HistoryPage /> },
      { path: "gallery", element: <GalleryPage /> },
      { path: "training", element: <TrainingPage /> },
      { path: "training/:runId", element: <RunDetailPage /> },
      { path: "evaluation", element: <EvaluationPage /> },
      { path: "evaluation/:name", element: <EvaluationPage /> },
      { path: "system", element: <SystemPage /> },
    ],
  },
])

