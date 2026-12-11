import { NavLink } from "react-router-dom"
import { useHealth } from "@/api/hooks"
import {
  Search,
  History,
  Users,
  LineChart,
  Scale,
  Cpu,
  Fingerprint,
  Sparkles,
} from "lucide-react"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar"

const navItems = [
  { title: "Investigate", url: "/investigate", icon: Search },
  { title: "How It Works", url: "/how-it-works", icon: Sparkles },
  { title: "History", url: "/history", icon: History },
  { title: "Gallery", url: "/gallery", icon: Users },
  { title: "Training", url: "/training", icon: LineChart },
  { title: "Evaluation", url: "/evaluation", icon: Scale },
  { title: "System", url: "/system", icon: Cpu },
]

export function AppSidebar() {
  const { data: health } = useHealth()
  return (
    <Sidebar collapsible="icon" className="border-r border-border">
      <SidebarHeader className="h-14 border-b border-border flex items-center justify-between px-3">
        <div className="flex items-center gap-2.5 overflow-hidden">
          <div className="h-7 w-7 rounded bg-primary/10 border border-primary/20 flex items-center justify-center shrink-0">
            <Fingerprint className="h-4 w-4 text-primary" />
          </div>
          <div className="flex flex-col group-data-[collapsible=icon]:hidden">
            <span className="text-xs font-semibold tracking-wide text-foreground uppercase">
              VisageTrace
            </span>
            <span className="text-[10px] text-muted-foreground font-mono">
              Forensic Station
            </span>
          </div>
        </div>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
            <SidebarMenu>
              {navItems.map((item) => (
                <SidebarMenuItem key={item.title}>
                  <SidebarMenuButton asChild tooltip={item.title}>
                    <NavLink
                      to={item.url}
                      className={({ isActive }) =>
                        isActive
                          ? "bg-accent text-accent-foreground font-medium"
                          : "text-muted-foreground hover:text-foreground hover:bg-muted/50"
                      }
                    >
                      <item.icon className="h-4 w-4 shrink-0" />
                      <span>{item.title}</span>
                    </NavLink>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter className="border-t border-border p-3">
        <div className="flex items-center justify-between text-xs text-muted-foreground group-data-[collapsible=icon]:justify-center">
          <span className="group-data-[collapsible=icon]:hidden text-[11px]">
            Engine
          </span>
          <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-muted/60 text-foreground border border-border">
            {health?.model_version ?? "—"}
          </span>
        </div>
      </SidebarFooter>
    </Sidebar>
  )
}

