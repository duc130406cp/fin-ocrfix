import type { Metadata, Viewport } from "next"
import { Be_Vietnam_Pro, IBM_Plex_Mono } from "next/font/google"

import "./globals.css"

const body = Be_Vietnam_Pro({
  variable: "--font-body",
  subsets: ["latin", "latin-ext", "vietnamese"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
})

// Google Fonts không có số 0 gạch nên chữ lẫn trong số được tô riêng
const ledger = IBM_Plex_Mono({
  variable: "--font-ledger",
  subsets: ["latin", "latin-ext", "vietnamese"],
  weight: ["400", "500", "600"],
  display: "swap",
})

export const metadata: Metadata = {
  title: "FinOCRFix",
  description: "OCR, sửa lỗi bằng Transformer và kiểm tra phương trình kế toán cho báo cáo tài chính tiếng Việt và tiếng Anh.",
}

export const viewport: Viewport = {
  themeColor: "#f2f5f1",
}

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="vi" className={`${body.variable} ${ledger.variable} h-full antialiased`}>
      <body className="min-h-full">
        {children}
      </body>
    </html>
  )
}
