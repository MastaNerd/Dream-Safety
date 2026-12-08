import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dream Safety",
  description: "Demo dashboard for weapon detection on a camera feed.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${GeistSans.variable} ${GeistMono.variable}`}
      suppressHydrationWarning
    >
      <body
        style={{ fontFamily: "var(--font-sans)" }}
        className="bg-background text-foreground"
      >
        {children}
      </body>
    </html>
  );
}
