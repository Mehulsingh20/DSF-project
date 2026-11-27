import os, re, time, requests
import pandas as pd
from datetime import datetime, timedelta, timezone

# ================== SETTINGS ==================
API_KEY   = "ebe56d3317412c514b170faf92bd88852890607db7c45ed830bcf87d68d2af2a"
CENTER    = (28.6139, 77.2090)      # New Delhi (lat, lon)
RADIUS_M  = 10000                   # 10 km
YEARS     = 3
OUT_DIR   = "cpcb_new_delhi_sensors"
# ==============================================

BASE = "https://api.openaq.org/v3"
H = {"X-API-Key": API_KEY}
os.makedirs(OUT_DIR, exist_ok=True)

end_dt   = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
start_dt = end_dt - timedelta(days=365 * YEARS)
START = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
END   = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url, params=None):
    """GET with rate-limit handling and retries."""
    for attempt in range(6):
        try:
            r = requests.get(url, headers=H, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(int(r.headers.get("x-ratelimit-reset", 60)) + 1)
            continue
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        if int(r.headers.get("x-ratelimit-remaining", 10)) < 2:
            time.sleep(int(r.headers.get("x-ratelimit-reset", 60)) + 1)
        return r.json()
    raise RuntimeError(f"Failed after retries: {url}")


def safe(text):
    """Make a string safe for use in a file name."""
    return re.sub(r'[\\/:*?"<>|]+', "_", str(text)).strip()


# 1) Find CPCB provider ID(s)
providers = get(f"{BASE}/providers", {"limit": 1000})["results"]
cpcb = [p for p in providers
        if "cpcb" in p["name"].lower() or "cpcb" in str(p.get("sourceName", "")).lower()]
if not cpcb:
    raise SystemExit("No CPCB provider found on OpenAQ.")
print("CPCB providers:", [(p["id"], p["name"]) for p in cpcb])
cpcb_ids = ",".join(str(p["id"]) for p in cpcb)

# 2) CPCB stations within 10 km of New Delhi
locs = get(f"{BASE}/locations", {
    "coordinates": f"{CENTER[0]},{CENTER[1]}",
    "radius": RADIUS_M,
    "providers_id": cpcb_ids,
    "limit": 1000,
})["results"]

# keep only stations that have data inside the 3-year window
def active(loc):
    last = (loc.get("datetimeLast") or {}).get("utc")
    return last is None or last >= START
locs = [l for l in locs if active(l)]
print(f"{len(locs)} CPCB stations within {RADIUS_M/1000:.0f} km")

# 3) Collect sensors
sensors = []
for loc in locs:
    for s in loc["sensors"]:
        sensors.append({
            "location_id": loc["id"],
            "station": loc["name"],
            "sensor_id": s["id"],
            "parameter": s["parameter"]["name"],
            "units": s["parameter"]["units"],
        })
print(f"{len(sensors)} sensors in total")

# save an index of what was found
pd.DataFrame(sensors).to_csv(os.path.join(OUT_DIR, "_sensor_index.csv"), index=False)


# 4) Download each sensor's hourly data
def fetch_sensor(sensor_id):
    rows, page = [], 1
    while True:
        j = get(f"{BASE}/sensors/{sensor_id}/hours", {
            "datetime_from": START, "datetime_to": END,
            "limit": 1000, "page": page,
        })
        res = j.get("results", [])
        rows += res
        if len(res) < 1000:
            break
        page += 1
    return rows


for i, s in enumerate(sensors, 1):
    sensor_name = f"{s['station']} {s['parameter']}"
    fname = f"Sensor {s['sensor_id']} ({safe(sensor_name)}).csv"
    path = os.path.join(OUT_DIR, fname)

    if os.path.exists(path):                      # resume support
        print(f"[{i}/{len(sensors)}] skip (already saved): {fname}")
        continue

    try:
        rows = fetch_sensor(s["sensor_id"])
    except Exception as e:
        print(f"[{i}/{len(sensors)}] FAILED {fname}: {e}")
        continue

    if not rows:
        print(f"[{i}/{len(sensors)}] no data: {fname}")
        continue

    df = pd.DataFrame([{
        "datetime_utc":   r["period"]["datetimeFrom"]["utc"],
        "datetime_local": r["period"]["datetimeFrom"]["local"],
        "value":          r["value"],
        "parameter":      s["parameter"],
        "units":          s["units"],
        "sensor_id":      s["sensor_id"],
        "location_id":    s["location_id"],
        "station":        s["station"],
    } for r in rows])
    df = df.drop_duplicates("datetime_utc").sort_values("datetime_utc")
    df.to_csv(path, index=False)
    print(f"[{i}/{len(sensors)}] saved {len(df)} rows -> {fname}")

print("Done. Files are in:", OUT_DIR)