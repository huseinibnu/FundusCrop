"""Reconciliation report for people: rekonsiliasi.html, opened in the browser.

Counts on top; then the images nothing was pulled out of ("Tidak tercrop"), grouped by reason with a
plain-language explanation; then plain lists (perlu dicek, belum diproses, dibuang, other formats,
folders with only JSON). Every row links to the original image and its folder.

A local file only: it holds file names of patient data, so never upload or share it.
"""
from __future__ import annotations

import collections
import html
from datetime import datetime
from pathlib import Path

from .outputs import CLEAN, REPORT, REVIEW

# Plain-language meaning of every reason/flag the programs write.
REASONS = {
    # CFP (autocrop)
    "no_fundus_field": "Tidak ada bidang fundus bulat: foto mata luar, gambar terlalu gelap, atau bukan CFP.",
    "count_mismatch": "Jumlah foto fundus di gambar berbeda dari OD/OS/ODS di JSON.",
    "low_confidence": "Lingkaran fundus ditemukan, tapi bentuknya kurang bulat atau ada yang keluar batas.",
    "possible_non_fundus": "Mungkin bukan fundus: banyak area putih (sklera/kertas) atau warna kulit.",
    "dark_image": "Foto sangat gelap; lingkaran ditemukan dengan ambang kecerahan cadangan.",
    "more_than_two_fields": "Lebih dari dua foto fundus dalam satu gambar; diberi nomor, bukan OD/OS.",
    "laterality_conflict": "Tebakan OD/OS dari posisi diskus optik berbeda dengan JSON (informasi saja).",
    # OCT
    "report_no_retina_bscan": "Laporan Nidek tanpa B-scan retina, misalnya ACA LINE (segmen anterior: sudut bilik mata depan, dengan coretan ukur). Memang bukan target.",
    "screen_not_macula_bscan": "Tangkapan layar viewer, tetapi bukan tab Macula (misalnya kornea). Memang bukan target.",
    "unknown_layout_no_bscan": "Layout halaman tidak dikenal dan tidak ada blok B-scan yang ditemukan.",
    "report_panel_not_found": "Laporan MACULA MAP, tetapi panel B-scan horizontal tidak ditemukan.",
    "report_panel_edges_not_found": "Laporan MACULA MAP, tetapi tepi panel B-scan tidak ditemukan.",
    "report_panel_bad_shape": "Laporan MACULA MAP, tetapi ukuran panel B-scan tidak seperti biasanya.",
    "report_panel_not_grey": "Laporan MACULA MAP, tetapi panel B-scan berisi warna (bukan grayscale).",
    "eye_conflict": "Huruf L/R di gambar berbeda dengan OD/OS di JSON.",
    "unknown_layout": "Halaman dari mesin/layout yang belum dikenal; arah scan dan hasilnya perlu dicek.",
    "no_retina_band": "Pita retina tidak terdeteksi di B-scan.",
    # both
    "eye_unknown": "OD/OS tidak bisa ditentukan (tidak ada JSON dan tidak terbaca dari gambar). Nama file memakai _x_.",
    "unreadable": "File gambar tidak bisa dibuka (rusak atau bukan gambar).",
}

# statuses that mean "nothing was pulled out of this file", with the reason when the status says it all
NOT_PULLED = {
    "tidak_tercrop": None,                                     # reason comes from the run
    "belum_diproses": "Belum diproses: run terhenti atau memakai --limit. Jalankan lagi run config-nya.",
    "format_tidak_dibaca": "Format file tidak dibaca program (hanya .jpg/.jpeg/.png).",
    "tanpa_gambar": "Folder hanya berisi JSON, tidak ada gambar.",
}


def explain(reason: str) -> str:
    """'a;b' -> plain-language sentences; unknown codes are shown as they are."""
    parts = [r for r in reason.split(";") if r] if reason else []
    return " ".join(REASONS.get(p, p) for p in parts)


def not_pulled(rows: list[dict]) -> list[tuple[str, str]]:
    """(file, reason in plain language) for every file nothing was pulled out of, sorted by reason."""
    items = []
    for row in rows:
        if row["status"] not in NOT_PULLED:
            continue
        reason = NOT_PULLED[row["status"]] or explain(row["reason"]) or "Tanpa keterangan"
        if row["status"] == "format_tidak_dibaca":
            reason = f"{reason} ({row['reason']})"
        items.append((row["source"], reason))
    return sorted(items, key=lambda item: (item[1], item[0]))


SECTIONS = [
    ("tidak_tercrop", "Tidak tercrop", "Gambar sudah diproses, tetapi tidak menghasilkan crop."),
    ("perlu_dicek", "Perlu dicek", "Crop sudah dibuat dan masih ada di folder perlu_dicek."),
    ("belum_diproses", "Belum diproses", "Belum ada di hasil: run terhenti atau memakai --limit. Jalankan lagi run config-nya."),
    ("dibuang_saat_review", "Dibuang saat review", "Crop sudah dibuat, lalu dihapus saat review."),
    ("format_tidak_dibaca", "Format tidak dibaca", "File selain .jpg/.jpeg/.png/.json; program tidak membacanya."),
    ("tanpa_gambar", "Folder hanya berisi JSON", "Tidak ada gambar di folder ini."),
]


def _link(path: Path, label: str) -> str:
    return f'<a href="{html.escape(path.resolve().as_uri())}" target="_blank">{label}</a>'


def write_html(rows: list[dict], summary: dict, input_dir: Path, out: Path) -> Path:
    input_dir, out = Path(input_dir), Path(out)
    s = summary["status"]
    cards = [("Gambar di folder sumber", summary["images_in_input"], ""),
             ("Tercrop", s["tercrop"], "ok"), ("Perlu dicek", s["perlu_dicek"], "warn"),
             ("Tidak tercrop", s["tidak_tercrop"], "bad"), ("Belum diproses", s["belum_diproses"], "warn"),
             ("Dibuang saat review", s["dibuang_saat_review"], ""), ("Folder hanya JSON", summary["folders_json_only"], "")]
    body = ['<div class="cards">'] + [f'<div class="card {c}"><b>{n}</b><span>{html.escape(t)}</span></div>' for t, n, c in cards] + ["</div>"]
    check = summary["images_in_input"] - sum(s.values())
    body.append(f'<p class="muted">Tercrop + perlu dicek + tidak tercrop + belum diproses + dibuang = '
                f'{sum(s.values())} dari {summary["images_in_input"]} gambar{"" if check == 0 else f" (selisih {check}!)"}. '
                f'Tanpa JSON: {summary["images_without_json"]} gambar.</p>')

    by_status = collections.defaultdict(list)
    for row in rows:
        by_status[row["status"]].append(row)
    for status, title, note in SECTIONS:
        items = by_status.get(status, [])
        if not items:
            continue
        body.append(f'<h2>{title} <span class="count">{len(items)}</span></h2><p class="muted">{note}</p>')
        # only the images nothing was pulled out of get their reason explained; the rest is a plain list
        groups = collections.defaultdict(list)
        for row in items:
            groups[row["reason"] if status == "tidak_tercrop" else ""].append(row)
        for reason, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if status == "tidak_tercrop":
                body.append(f'<h3>{html.escape(explain(reason) or "Tanpa keterangan")} <span class="count">{len(group)}</span>'
                            f'<code>{html.escape(reason)}</code></h3>')
            body.append('<table><thead><tr><th>#</th><th>Folder</th><th>Nama file</th><th>JSON</th><th>Hasil crop</th><th>Buka</th></tr></thead><tbody>')
            for i, row in enumerate(sorted(group, key=lambda r: r["source"]), 1):
                source = row["source"].rstrip("/")
                folder_path = input_dir / row["folder"] if row["folder"] else input_dir
                name = source.rsplit("/", 1)[-1] if status != "tanpa_gambar" else "—"
                crops = []
                for f in (x for x in row["files"].split(";") if x):
                    where = CLEAN if (out / CLEAN / f).exists() else (REVIEW if (out / REVIEW / f).exists() else None)
                    crops.append(_link(out / where / f, html.escape(f)) + f' <small>({where})</small>' if where else f"<s>{html.escape(f)}</s>")
                opens = [_link(folder_path, "folder")]
                if status != "tanpa_gambar":
                    opens.insert(0, _link(input_dir / source, "gambar"))
                body.append(f'<tr><td>{i}</td><td>{html.escape(row["folder"])}</td><td>{html.escape(name)}</td>'
                            f'<td>{html.escape(row["json"])}</td><td>{"<br>".join(crops) or "—"}</td><td>{" · ".join(opens)}</td></tr>')
            body.append("</tbody></table>")
    if not any(by_status.get(k) for k, *_ in SECTIONS[:4]):
        body.append('<p class="ok-note">Semua gambar tercrop dan tidak ada yang perlu dicek.</p>')

    page = f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rekonsiliasi {html.escape(out.name)}</title>
<style>
:root {{ --bg:#fff; --fg:#1d2433; --muted:#5f6b7a; --line:#e3e7ee; --head:#f4f6f9; --ok:#1f7a4d; --warn:#9a6700; --bad:#b42318; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171c; --fg:#e6e9ef; --muted:#9aa4b2; --line:#2a2f38; --head:#1c2027; --ok:#4cc38a; --warn:#e3b341; --bad:#f47067; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,Segoe UI,sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:28px 0 2px; }}
h3 {{ font-size:14px; margin:16px 0 6px; font-weight:600; }} h3 code {{ margin-left:8px; font-weight:400; color:var(--muted); }}
.muted, small {{ color:var(--muted); }} .count {{ font-weight:400; color:var(--muted); }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; margin:12px 0; }}
.card {{ border:1px solid var(--line); border-radius:8px; padding:10px; }} .card b {{ display:block; font-size:22px; }}
.card.ok b {{ color:var(--ok); }} .card.warn b {{ color:var(--warn); }} .card.bad b {{ color:var(--bad); }}
input {{ width:100%; box-sizing:border-box; padding:8px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); margin:8px 0; }}
table {{ width:100%; border-collapse:collapse; margin-bottom:8px; }} th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; vertical-align:top; }}
th {{ background:var(--head); font-weight:600; }} td {{ word-break:break-all; }} a {{ color:inherit; }}
.ok-note {{ color:var(--ok); font-weight:600; }}
</style></head><body>
<h1>Rekonsiliasi: {html.escape(out.name)}</h1>
<p class="muted">Sumber: {html.escape(str(input_dir))} · dibuat {datetime.now():%d-%m-%Y %H:%M}. File lokal berisi nama file data pasien — jangan diunggah atau dibagikan.</p>
<input id="q" placeholder="Cari nama file atau folder…" oninput="filter(this.value)">
{''.join(body)}
<script>
function filter(q) {{
  q = q.toLowerCase();
  document.querySelectorAll('tbody tr').forEach(tr => {{ tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none'; }});
}}
</script>
</body></html>
"""
    path = out / REPORT
    path.write_text(page, encoding="utf-8")
    return path
