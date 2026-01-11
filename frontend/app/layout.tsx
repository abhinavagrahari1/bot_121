import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Medical Chatbot - Multi-Search",
  description: "Medical chatbot with OpenAI, Clinical-BERT, and Hybrid search",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

