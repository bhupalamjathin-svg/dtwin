import os, requests

FILES = {
    97: "healthy",
    105: "ir_fault", 118: "ball_fault", 130: "or_fault",       # 0.007" faults
    169: "ir_fault", 185: "ball_fault", 197: "or_fault",       # 0.014" faults
    209: "ir_fault", 222: "ball_fault", 234: "or_fault",       # 0.021" faults
}
BASE = "https://engineering.case.edu/sites/default/files"
OUT = os.path.join("data", "raw", "cwru")
os.makedirs(OUT, exist_ok=True)

for fid, label in FILES.items():
    dest = os.path.join(OUT, f"{fid}.mat")
    if os.path.exists(dest):
        print(f"{fid}.mat exists"); continue
    url = f"{BASE}/{fid}.mat"
    print("downloading", url)
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    open(dest, "wb").write(r.content)
    print(f"  saved ({len(r.content)//1024} KB)")
print("done")
