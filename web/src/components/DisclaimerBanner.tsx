import { AlertTriangle } from "lucide-react";
import { DISCLAIMER_TEXT } from "@/lib/api";

export function DisclaimerBanner({ variant }: { variant: "top" | "footer" }) {
  if (variant === "top") {
    return (
      <div className="w-full border-b border-amber-300/60 bg-amber-50 px-4 py-2 text-xs text-amber-950 dark:border-amber-800/50 dark:bg-amber-950/50 dark:text-amber-200">
        <div className="mx-auto flex max-w-7xl items-center justify-center gap-2 text-center font-medium">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>{DISCLAIMER_TEXT}</span>
        </div>
      </div>
    );
  }

  return (
    <footer className="mt-12 border-t border-slate-200 bg-white/80 px-4 py-6 text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-900/70 dark:text-slate-400">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 sm:flex-row">
        <p className="font-medium text-slate-700 dark:text-slate-300">
          Alertify — Multi-Hazard Risk Assessment (HazardWatch AI)
        </p>
        <p className="text-center sm:text-right">{DISCLAIMER_TEXT}</p>
      </div>
    </footer>
  );
}
