import "./globals.css"
import Sidebar from "@/components/Sidebar";

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <title>Pain Assessment</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      </head>
      <body>
        <div className="flex h-screen">
          <Sidebar />
          <div className="flex-1 flex flex-col">
            <header className="h-16 px-6 flex items-center justify-between bg-slate-900/80 border-b border-slate-800 shadow">
              <h2 className="text-lg md:text-xl font-semibold">Pain Assessment Dashboard</h2>
              <div className="text-sm text-slate-500">v1.0</div>
            </header>
            <main className="flex-1 overflow-y-auto p-6 space-y-6">{children}</main>
          </div>
        </div>
      </body>
    </html>
  );
}
