"""Find Creative-Commons (CC BY) oil portrait videos of the old-master layered process
(underpainting -> glazes -> sfumato) on YouTube; writes out/human_videos/master/selected.json.

    python -m vla.find_master_videos
"""
import json
import os
import subprocess
import sys

OUT = "out/human_videos/master"
QUERIES = [
    "How To Paint Sfumato Like Leonardo Da Vinci", "Richard Barton Studio portrait",
    "oil portrait underpainting glazing", "grisaille portrait oil painting", "verdaccio portrait oil",
    "old master portrait painting technique", "flemish technique portrait oil", "da vinci painting technique sfumato",
    "oil portrait painting layer by layer", "imprimatura portrait oil", "brown underpainting portrait oil timelapse",
    "classical realism portrait oil demonstration", "rembrandt technique portrait oil", "glazing oil portrait timelapse",
    "indirect painting portrait oil", "dead layer portrait oil painting", "mischtechnik portrait",
]
SEED = ["YHHx7ckz7V8"]


def ytdlp(*args):
    r = subprocess.run([sys.executable, "-m", "yt_dlp", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return r.stdout.splitlines()


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = list(SEED)
    for q in QUERIES:
        # the "sp" filter limits YouTube search to Creative Commons uploads
        url = "https://www.youtube.com/results?search_query=" + q.replace(" ", "+") + "&sp=EgIwAQ%3D%3D"
        ids += ytdlp("--flat-playlist", "--playlist-end", "20", "--print", "%(id)s", url)
    ids = list(dict.fromkeys(i for i in ids if len(i) == 11))
    print(len(ids), "candidates", flush=True)
    sel = []
    for i in ids:
        line = ytdlp("--skip-download", "--print", "%(id)s\t%(title)s\t%(uploader)s\t%(duration)s\t%(license)s\t%(height)s",
                     f"https://www.youtube.com/watch?v={i}")
        if not line:
            continue
        vid, title, up, dur, lic, h = (line[-1].split("\t") + [""] * 6)[:6]
        ok = "Creative Commons" in lic and dur.isdigit() and 60 <= int(dur) <= 4 * 3600
        print(("OK  " if ok else "--  ") + f"{vid} {lic[:30]} {dur}s {title[:70]}", flush=True)
        if ok:
            sel.append({"id": vid, "title": title, "uploader": up, "duration": int(dur), "license": lic,
                        "url": f"https://www.youtube.com/watch?v={vid}", "height": h})
    json.dump(sel, open(os.path.join(OUT, "candidates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(sel), "CC videos", flush=True)


if __name__ == "__main__":
    main()
