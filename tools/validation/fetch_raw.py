# Camera RAW samples for the validation harness: from each camera folder on
# raw.pixls.us (public domain, CC0), the largest file under 40 MB.
#
#   python3 tools/validation/fetch_raw.py MEDIA_DIR/raw
import re, subprocess, sys, urllib.parse, os
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cams = ["Canon/EOS%20R5", "Canon/EOS%205D%20Mark%20IV", "Canon/EOS%20R6", "Nikon/Z%206", "Nikon/D850", "Nikon/Z%208",
        "Sony/ILCE-7M3", "Sony/ILCE-7RM4", "Sony/ILCE-7M4", "Fujifilm/X-T3", "Fujifilm/X-T4", "Fujifilm/GFX%20100S",
        "Panasonic/DC-GH5", "Panasonic/DC-S5", "Olympus/E-M1MarkII", "OM%20Digital%20Solutions/OM-1",
        "Apple/iPhone%2014%20Pro", "Apple/iPhone%2012%20Pro", "Google/Pixel%207%20Pro", "DJI/FC3582", "Pentax/K-1",
        "Leica/M10", "Leica%20Camera%20AG/LEICA%20Q2", "Hasselblad/X2D%20100C", "Sigma/fp", "GoPro/HERO10%20Black"]
mult = {"K": 1e3, "M": 1e6, "G": 1e9}
def size(s):
    s = s.strip()
    return float(s[:-1]) * mult[s[-1]] if s[-1] in mult else float(s)
for cam in cams:
    url = f"https://raw.pixls.us/data/{cam}/"
    html = subprocess.run(["curl", "-sL", "--max-time", "30", url], capture_output=True, text=True).stdout
    rows = re.findall(r'href="([^"/?][^"]*)">[^<]*</a></td><td[^>]*>[^<]*</td><td[^>]*>\s*([\d.]+[KMG]?)\s*<', html)
    rows = [(f, size(s)) for f, s in rows if not f.endswith("/") and size(s) < 40e6]
    if not rows:
        print(f"{cam}: nothing", flush=True); continue
    f, s = max(rows, key=lambda r: r[1])
    name = urllib.parse.unquote(cam).replace("/", "_").replace(" ", "_") + "_" + urllib.parse.unquote(f).replace(" ", "_")
    dst = os.path.join(out, name)
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sL", "--max-time", "300", "-o", dst, url + f], check=False)
    print(f"{cam}: {f} {s/1e6:.0f} MB", flush=True)
