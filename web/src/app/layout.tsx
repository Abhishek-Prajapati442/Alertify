import type { Metadata } from "next";
import "./globals.css";
import { Navbar } from "@/components/Navbar";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { ThemeProvider } from "@/components/ThemeProvider";

export const metadata: Metadata = {
  title: "Alertify — Multi-Hazard Risk Assessment (HazardWatch AI)",
  description:
    "Educational multi-hazard risk estimates for earthquake, flood, cyclone, and landslide using live open geophysical data and calibrated ML.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        className="font-sans min-h-screen bg-slate-50 text-slate-900 antialiased transition-colors dark:bg-slate-950 dark:text-slate-100 flex flex-col"
      >
        <ThemeProvider>
          <DisclaimerBanner variant="top" />
          <Navbar />
          <main className="flex-1">{children}</main>
          <DisclaimerBanner variant="footer" />
        </ThemeProvider>
      </body>
    </html>
  );
}
