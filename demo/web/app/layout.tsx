import type { Metadata, Viewport } from "next"
import { Be_Vietnam_Pro, IBM_Plex_Mono } from "next/font/google"

import "./globals.css"

// Kiểu chữ do người Việt thiết kế cho tiếng Việt.
const body = Be_Vietnam_Pro({
  variable: "--font-body",
  subsets: ["latin", "latin-ext", "vietnamese"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
})

// Font máy chữ của IBM (hãng từng làm máy kế toán) cho các dòng văn bản: chữ số đều độ rộng,
// có dấu tiếng Việt. Bản Google Fonts không có số 0 gạch, nên chữ cái lẫn trong số được tô riêng.
const ledger = IBM_Plex_Mono({
  variable: "--font-ledger",
  subsets: ["latin", "latin-ext", "vietnamese"],
  weight: ["400", "500", "600"],
  display: "swap",
})

export const metadata: Metadata = {
  title: "fin-ocrfix: soát lỗi OCR báo cáo tài chính",
  description: "So sánh cách các mô hình Transformer sửa lỗi OCR trong báo cáo tài chính tiếng Việt và tiếng Anh.",
}

export const viewport: Viewport = {
  themeColor: "#f2f5f1",
}

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="vi" className={`${body.variable} ${ledger.variable} h-full antialiased`}>
      <body className="min-h-full">
        <a
          href="#ket-qua"
          className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-sm focus:bg-sheet focus:px-3 focus:py-2 focus:ring-2 focus:ring-ring"
        >
          Bỏ qua tới kết quả
        </a>
        {children}
      </body>
    </html>
  )
}
