import type { Metadata } from "next";
import { Fraunces, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const fraunces = Fraunces({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  variable: "--font-display",
});

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
});

export const metadata: Metadata = {
  title: "PawLift Studio — Zero-Cost AI Fundraising Engine for PetFinder.my",
  description:
    "100% client-side ML triage, pixel-level photo doctor, fundraising poster studio, anti-bot sponsor match filter, and unit economics ($0.00 / 1k MAU).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${fraunces.variable} ${plusJakarta.variable}`}>
      <body className="min-h-screen antialiased selection:bg-[#1d5c48] selection:text-white">
        {children}
      </body>
    </html>
  );
}
