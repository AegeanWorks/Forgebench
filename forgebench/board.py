"""Static leaderboard generator: results JSON in, HTML+JSON site out."""
import html
import json
from pathlib import Path


def _esc(value):
    return html.escape(str(value), quote=True)


def build_board(result_paths, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for path in result_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            results.append(data)
    real = [r for r in results if r.get("verification_tier") != "fake"]
    fake = [r for r in results if r.get("verification_tier") == "fake"]
    index = {"results": results, "n_real": len(real), "n_fake_pipeline": len(fake)}
    (out / "results.json").write_text(json.dumps(index, indent=1, sort_keys=True),
                                      encoding="utf-8")

    def table(rows, title):
        lines = ["<h2>" + _esc(title) + "</h2>", "<table>",
                 "<tr><th>candidate</th><th>verdict</th><th>division</th>"
                 "<th>delta_pp</th><th>mcnemar_p</th><th>alpha</th>"
                 "<th>wall_ms</th><th>tier</th></tr>"]
        for r in rows:
            stats = r.get("stats") or {}
            lines.append(
                "<tr><td>" + _esc(r.get("candidate", "?")) + "</td><td>"
                + _esc(r.get("verdict", "?")) + "</td><td>"
                + _esc(r.get("division", "?")) + "</td><td>"
                + _esc(stats.get("delta_pp", "")) + "</td><td>"
                + _esc(stats.get("mcnemar_p", "")) + "</td><td>"
                + _esc(r.get("alpha", "")) + "</td><td>"
                + _esc(r.get("wall_ms", "")) + "</td><td>"
                + _esc(r.get("verification_tier", "?")) + "</td></tr>")
        lines.append("</table>")
        return "\n".join(lines)

    gains = [r for r in real if r.get("verdict") == "gain_candidate"]
    gains.sort(key=lambda r: -float((r.get("stats") or {}).get("delta_pp", 0)))
    page = ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>ForgeBench leaderboard</title></head><body>"
            "<h1>ForgeBench leaderboard</h1>"
            "<p>Public reasoning/coding benchmark. gain_candidate means a "
            "dev-slice gain past the corrected alpha; adoption additionally "
            "needs the async full public suites.</p>"
            + table(gains, "Gain candidates (real backends)")
            + table(real, "All real-backend results")
            + table(fake, "Pipeline tests (fake backend, never gains)")
            + "</body></html>\n")
    (out / "index.html").write_text(page, encoding="utf-8")
    return index