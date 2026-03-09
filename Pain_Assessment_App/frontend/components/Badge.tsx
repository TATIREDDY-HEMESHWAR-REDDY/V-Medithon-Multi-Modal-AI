export default function Badge({ status }: { status: string }) {
  const base = "badge";
  switch (status.toLowerCase()) {
    case "success":
    case "finished":
      return <span className={`${base} badge-success`}>Success</span>;
    case "running":
      return <span className={`${base} badge-running`}>Running</span>;
    case "failed":
      return <span className={`${base} badge-failed`}>Failed</span>;
    default:
      return <span className={`${base} badge-default`}>{status}</span>;
  }
}
