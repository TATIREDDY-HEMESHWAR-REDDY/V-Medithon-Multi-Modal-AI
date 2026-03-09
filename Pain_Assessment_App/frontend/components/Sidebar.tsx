"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Live" },
  { href: "/runs", label: "Runs" },
];

export default function Sidebar() {
  const pathname = usePathname();
  return (
    <aside className="w-64 bg-slate-900/80 border-r border-slate-800 flex flex-col">
      <div className="h-16 flex items-center justify-center border-b border-slate-800">
        <h1 className="text-xl font-bold tracking-tight text-brand-500">
          Pain<span className="text-slate-200">AI</span>
        </h1>
      </div>
      <nav className="flex-1 p-4 space-y-2">
        {links.map((link) => (
          <Link
            key={link.href}
            href={link.href}
            className={`block px-3 py-2 rounded-md text-sm font-medium ${
              pathname === link.href
                ? "bg-brand-500 text-white"
                : "hover:bg-slate-800 hover:text-brand-400"
            }`}
          >
            {link.label}
          </Link>
        ))}
      </nav>
      <footer className="p-4 text-xs text-slate-500 border-t border-slate-800">
        MLflow logging • Auto-refresh ~10s
      </footer>
    </aside>
  );
}
