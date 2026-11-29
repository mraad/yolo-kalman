"""Cut the README GIF and the manual figures (docs/img/) out of overlay videos. Needs ffmpeg on PATH.

Make the overlay videos first (GPU host):
  ./run.sh scripts/track.py clips/Inbound_B_Branch_train__March_2021.webm clips/Traffic_on_Slovenska_street.webm \
      clips/Starling_bathing_one_sparrow_eating_two_doves_walking_around.webm \
      clips/Soundscapes_of_Norrk_ping__4____Train_station.webm --out results/real --overlay
  ./run.sh scripts/eval_synth.py --overlay          # results/synth/synth_gap120_tracks.mp4

usage: python3 scripts/render_docs_media.py --real results/real --synth results/synth [--out docs/img]
Frame numbers are 0-based, as printed by the overlay ("frame N"). Check the ids in the captions after a re-render.
"""
import argparse
import subprocess
from pathlib import Path

STILLS = {  # manual figures 7-9: (overlay video stem, frame)
    "traffic": ("Traffic_on_Slovenska_street", 700),
    "doves": ("Starling_bathing_one_sparrow_eating_two_doves_walking_around", 6000),
    "station": ("Soundscapes_of_Norrk_ping__4____Train_station", 1200),
}
GIF = ("Inbound_B_Branch_train__March_2021", 77, 181, 12)   # README: frames 77-181 at 12 fps
STRIP = ("synth_gap120", (115, 200, 300))                    # manual figure 5


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, default=Path("results/real"))
    ap.add_argument("--synth", type=Path, default=Path("results/synth"))
    ap.add_argument("--out", type=Path, default=Path("docs/img"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (stem, n) in STILLS.items():
        ff("-i", str(a.real / f"{stem}_tracks.mp4"), "-vf", f"select=eq(n\\,{n}),scale=640:360:flags=lanczos",
           "-frames:v", "1", "-q:v", "4", str(a.out / f"{name}.jpg"))
    stem, f0, f1, fps = GIF
    ff("-i", str(a.real / f"{stem}_tracks.mp4"), "-vf",
       f"select=between(n\\,{f0}\\,{f1}),setpts=N/30/TB,fps={fps},scale=640:-2:flags=lanczos,"
       "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
       "-loop", "0", str(a.out / "tracking.gif"))
    stem, frames = STRIP
    src = str(a.synth / f"{stem}_tracks.mp4")
    inputs = [x for _ in frames for x in ("-i", src)]
    # top 2.2:1 band of each frame (persons 1 and 3), 440x200 per panel so the id labels stay readable
    chains = ";".join(f"[{i}:v]select=eq(n\\,{n}),crop=iw:trunc(iw/2.2/2)*2:0:0,scale=440:200:flags=lanczos[v{i}]"
                      for i, n in enumerate(frames))
    ff(*inputs, "-filter_complex", f"{chains};{''.join(f'[v{i}]' for i in range(len(frames)))}hstack=inputs={len(frames)}",
       "-frames:v", "1", "-q:v", "4", str(a.out / "strip_g120.jpg"))
    for f in sorted(a.out.iterdir()):
        print(f, f.stat().st_size // 1024, "KiB")


if __name__ == "__main__":
    main()
