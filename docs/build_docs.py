"""Build docs/index.html (usage: python3 docs/build_docs.py) from docs/index.src.html: embed images, throughput and MOT17 charts, table rows."""
import base64, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
img = root / "docs/img"
src = (root / "docs/index.src.html").read_text()
a = json.loads((root / "results/bench/bench_lqreid_gpu_hungarian.json").read_text())
b = json.loads((root / "results/bench/bench_lqreid_lapjv.json").read_text())
assert [r["streams"] for r in a] == [r["streams"] for r in b]

# chart: grouped bars, y 0..6000
W, H, L, R, T, B = 640, 300, 60, 14, 24, 44
pw, ph, ymax = W - L - R, H - T - B, 6000
y = lambda v: T + ph - v / ymax * ph
g = pw / len(a); bw = 30
out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Grouped bars of total frames per second for 1, 4, 8, 16 and 32 streams; GPU Hungarian is higher at every stream count.">']
for t in range(0, ymax + 1, 1500):
    out.append(f'<line x1="{L}" x2="{W-R}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
    out.append(f'<text x="{L-8}" y="{y(t)+4:.1f}" text-anchor="end" class="t-sm">{t:,}</text>')
out.append(f'<text x="{L-8}" y="{T-10}" text-anchor="end" class="t-sm">fps</text>')
for i, (ra, rb) in enumerate(zip(a, b)):
    cx = L + g * (i + 0.5)
    for k, (r, cls, dx) in enumerate(((ra, "bar1", -bw - 1), (rb, "bar2", 1))):
        v = r["fps_total"]; top = y(v); h = T + ph - top
        # 4px rounded top, square at baseline
        x0 = cx + dx
        out.append(f'<path class="{cls}" d="M{x0:.1f},{T+ph} V{top+4:.1f} Q{x0:.1f},{top:.1f} {x0+4:.1f},{top:.1f} H{x0+bw-4:.1f} '
                   f'Q{x0+bw:.1f},{top:.1f} {x0+bw:.1f},{top+4:.1f} V{T+ph} Z"><title>{r["streams"]} streams, '
                   f'{"GPU Hungarian" if k == 0 else "lapjv"}: {v:,.0f} fps</title></path>')
        out.append(f'<text x="{x0+bw/2:.1f}" y="{top-6:.1f}" text-anchor="middle" class="t-sm">{v:,.0f}</text>')
    out.append(f'<text x="{cx:.1f}" y="{T+ph+18}" text-anchor="middle">{ra["streams"]}</text>')
out.append(f'<line x1="{L}" x2="{W-R}" y1="{T+ph}" y2="{T+ph}" class="ln"/>')
out.append(f'<text x="{L+pw/2:.1f}" y="{H-6}" text-anchor="middle" class="t-sm">parallel streams (2 GPUs; 1 GPU for 1 stream)</text>')
out.append("</svg>")
chart = "\n".join(out)

rows = []
for ra, rb in zip(a, b):
    util = " / ".join(f'{s.get("util_mean", 0):.0f} %' for s in ra["nvml"])
    pg = list(ra["per_gpu"].values()); n = len(pg)
    tr = [sum(v["tracker"][k] for v in pg) / n for k in ("gpu_pre", "match", "gpu_post")]
    rows.append(f'<tr><td class="n">{ra["streams"]}</td><td class="n">{ra["fps_total"]:,.0f}</td><td class="n">{rb["fps_total"]:,.0f}</td>'
                f'<td class="n">{ra["fps_total"]/rb["fps_total"]:.2f}×</td><td class="n">{util}</td>'
                f'<td class="n">{tr[0]:.2f} / {tr[1]:.2f} / {tr[2]:.2f}</td></tr>')
# MOT17 val HOTA, horizontal bars (results/mot17_1280/metrics.json from scratch/eval_mot17.py)
m = json.loads((root / "results/mot17_1280/metrics.json").read_text())
order = [("ours", "ours, default settings"), ("ours no-reid", "ours, no re-ID"), ("ours ByteTrack-like", "ours, ByteTrack-like"),
         ("ours crowd", "ours, crowd option"), ("ours tuned", "ours, 3 settings changed"), ("lib ByteTrack", "library ByteTrack"),
         ("lib BoTSORT", "library BoT-SORT"), ("lib OCSORT", "library OC-SORT")]
W2, L2, rh, xmax = 640, 190, 30, 60
x2 = lambda v: L2 + v / xmax * (W2 - L2 - 50)
H2 = 20 + rh * len(order) + 34
mo = [f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Horizontal bars of HOTA in percent on MOT17 val at 736 by 1280 for seven trackers.">']
for t in range(0, xmax + 1, 10):
    mo.append(f'<line x1="{x2(t):.1f}" x2="{x2(t):.1f}" y1="14" y2="{20 + rh * len(order)}" class="grid"/>')
    mo.append(f'<text x="{x2(t):.1f}" y="{H2 - 18}" text-anchor="middle" class="t-sm">{t}</text>')
for i, (k, label) in enumerate(order):
    v = m[k]["HOTA"] * 100; yy = 20 + rh * i
    mo.append(f'<text x="{L2 - 8}" y="{yy + 17}" text-anchor="end">{label}</text>')
    mo.append(f'<rect class="{"bar2" if k.startswith("lib") else "bar1"}" x="{L2}" y="{yy + 4}" width="{x2(v) - L2:.1f}" height="{rh - 10}" rx="2">'
              f'<title>{label}: HOTA {v:.1f} %</title></rect>')
    mo.append(f'<text x="{x2(v) + 6:.1f}" y="{yy + 17}" class="t-sm">{v:.1f}</text>')
mo.append(f'<text x="{L2 + (W2 - L2 - 50) / 2:.1f}" y="{H2 - 2}" text-anchor="middle" class="t-sm">HOTA (%)</text>')
mo.append("</svg>")
src = src.replace("{{MOT17_CHART}}", "\n".join(mo))

src = src.replace("{{CHART}}", chart).replace("{{TPUT_ROWS}}", "\n".join(rows))
for name in ("strip_g120", "traffic", "doves", "station"):
    data = base64.b64encode((img / f"{name}.jpg").read_bytes()).decode()
    src = src.replace("{{IMG:%s}}" % name, "data:image/jpeg;base64," + data)
assert "{{" not in src, src[src.index("{{"):src.index("{{") + 40]
(root / "docs/index.html").write_text(src)
print(len(src) // 1024, "KiB")
