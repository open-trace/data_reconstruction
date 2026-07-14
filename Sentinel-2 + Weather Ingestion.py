"""
============================================================================
Agricultural Data Ingestion — Sentinel-2 (STAC) + Weather -> curated Parquet
============================================================================
Companion to agri_reconstruction_sagemaker_starter.py. This module builds the
"raw -> curated" front of the pipeline (Layers 1-2 of the architecture):

    Sentinel-2 L2A   ── STAC (Earth Search on AWS) ──┐
    Weather (daily)  ── Open-Meteo ERA5 archive   ───┤──► harmonize ──► QC ──►
                                                     │        Parquet (S3)
    (extend: soil probes, farmer notes)  ────────────┘

Design choices that matter:
  * Sentinel-2 L2A is queried via the STAC API (Element84 "Earth Search"),
    which indexes the free Sentinel-2 Cloud-Optimized GeoTIFFs on AWS. We read
    ONLY the small windows we need via rasterio's windowed reads — never whole
    scenes. This is what makes cloud-native EO ingestion cheap.
  * NDVI is computed from bands B08 (NIR) and B04 (Red); the SCL band gives a
    per-pixel cloud/shadow mask so we drop bad pixels instead of averaging them
    into the field mean.
  * Weather pulls ERA5 reanalysis (gap-free, science-grade) so the water-balance
    drivers (rain, ET0, temp, radiation) are complete even when stations aren't.
  * Everything lands as tidy per-(field, date) rows -> the exact shape the
    reconstruction starter and SageMaker Feature Store expect.

Runs standalone for a single field/date-range, or inside a SageMaker Processing
job (see the __main__ block). SageMaker geospatial images ship these libs.

Dependencies (present in SageMaker geospatial / GDAL images):
    pystac-client, rasterio, numpy, pandas, requests, shapely, awswrangler(optional)
============================================================================
"""

from __future__ import annotations
import datetime as dt
from dataclasses import dataclass, field as dc_field
from typing import Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# CONFIG — one field's area of interest and the season to reconstruct
# ----------------------------------------------------------------------------
@dataclass
class FieldSpec:
    field_id: str
    lon: float                      # centroid longitude (WGS84)
    lat: float                      # centroid latitude  (WGS84)
    start: str                      # ISO date, e.g. "2024-04-01"
    end: str                        # ISO date, e.g. "2024-09-30"
    buffer_m: float = 100.0         # half-size of the sampling box, metres
    max_cloud_scene: int = 60       # skip scenes cloudier than this (%)

    def bbox(self) -> list[float]:
        """Approx WGS84 bbox around the centroid (good enough for a field)."""
        dlat = self.buffer_m / 111_320.0
        dlon = self.buffer_m / (111_320.0 * np.cos(np.radians(self.lat)))
        return [self.lon - dlon, self.lat - dlat,
                self.lon + dlon, self.lat + dlat]


STAC_URL = "https://earth-search.aws.element84.com/v1"   # Sentinel-2 on AWS
S2_COLLECTION = "sentinel-2-l2a"


# ----------------------------------------------------------------------------
# 1.  SENTINEL-2 NDVI  — cloud-native windowed reads via STAC
# ----------------------------------------------------------------------------
def fetch_sentinel_ndvi(spec: FieldSpec) -> pd.DataFrame:
    """Return one row per usable Sentinel-2 pass: date + cloud-masked mean NDVI.

    Only the small AOI window of each COG is read (windowed rasterio), so this
    is fast and cheap even over a long season."""
    from pystac_client import Client
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.warp import transform_bounds

    cat = Client.open(STAC_URL)
    search = cat.search(
        collections=[S2_COLLECTION],
        bbox=spec.bbox(),
        datetime=f"{spec.start}/{spec.end}",
        query={"eo:cloud_cover": {"lt": spec.max_cloud_scene}},
    )
    items = sorted(search.items(), key=lambda it: it.datetime)
    rows = []
    for it in items:
        assets = it.assets
        try:
            red_href = assets["red"].href    # B04
            nir_href = assets["nir"].href    # B08
            scl_href = assets["scl"].href    # scene classification (cloud mask)
        except KeyError:
            continue

        def read_window(href):
            with rasterio.open(href) as ds:
                # reproject the WGS84 bbox into the asset's CRS, then window it
                left, bottom, right, top = transform_bounds(
                    "EPSG:4326", ds.crs, *spec.bbox())
                win = from_bounds(left, bottom, right, top, ds.transform)
                return ds.read(1, window=win).astype("float32")

        red, nir, scl = read_window(red_href), read_window(nir_href), read_window(scl_href)

        # SCL codes to KEEP: 4=veg, 5=bare soil, 6=water, 7=unclassified,
        # 11=snow. DROP: 3=cloud shadow, 8/9=cloud, 10=cirrus, 2=dark, 1=sat.
        keep = np.isin(scl.astype(int), [4, 5, 6, 7, 11])
        if keep.sum() == 0:
            continue

        ndvi = (nir - red) / (nir + red + 1e-6)
        ndvi_valid = ndvi[keep & np.isfinite(ndvi)]
        if ndvi_valid.size == 0:
            continue

        rows.append({
            "field_id": spec.field_id,
            "date": pd.Timestamp(it.datetime).normalize().tz_localize(None),
            "ndvi_obs": float(np.clip(ndvi_valid.mean(), -1, 1)),
            "ndvi_pixels": int(ndvi_valid.size),
            "scene_cloud_pct": float(it.properties.get("eo:cloud_cover", np.nan)),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 2.  WEATHER  — gap-free ERA5 daily drivers for the water balance
# ----------------------------------------------------------------------------
def fetch_weather(spec: FieldSpec) -> pd.DataFrame:
    """Daily rain, temp, radiation and reference ET0 from the ERA5 archive
    (Open-Meteo). Gap-free by construction — ideal as physics drivers."""
    import requests
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": spec.lat, "longitude": spec.lon,
        "start_date": spec.start, "end_date": spec.end,
        "daily": ",".join([
            "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "shortwave_radiation_sum",
            "et0_fao_evapotranspiration",
        ]),
        "timezone": "UTC",
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "tmax": d["temperature_2m_max"],
        "tmin": d["temperature_2m_min"],
        "rain": d["precipitation_sum"],
        "srad": d["shortwave_radiation_sum"],
        "et0": d["et0_fao_evapotranspiration"],
    })


# ----------------------------------------------------------------------------
# 3.  HARMONIZE + QC  — regular daily grid, physical range checks (flag, keep)
# ----------------------------------------------------------------------------
def harmonize_and_qc(spec: FieldSpec, ndvi: pd.DataFrame,
                     weather: pd.DataFrame) -> pd.DataFrame:
    """Join onto a continuous daily calendar (so gaps are explicit NaNs),
    add QC flags, and emit the tidy per-(field, date) table."""
    cal = pd.DataFrame({"date": pd.date_range(spec.start, spec.end, freq="D")})
    df = cal.merge(weather, on="date", how="left")
    df = df.merge(ndvi[["date", "ndvi_obs", "ndvi_pixels", "scene_cloud_pct"]]
                  if not ndvi.empty else pd.DataFrame(columns=["date"]),
                  on="date", how="left")
    df.insert(0, "field_id", spec.field_id)

    # ---- QC: physical range checks. Flag, do not delete. ----
    df["qc_flag"] = ""
    def flag(mask, tag):
        df.loc[mask, "qc_flag"] = (df.loc[mask, "qc_flag"] + f"{tag};")

    flag(df["ndvi_obs"].notna() & ~df["ndvi_obs"].between(-1, 1), "ndvi_range")
    flag(df["rain"].notna() & (df["rain"] < 0), "neg_rain")
    flag(df["et0"].notna() & (df["et0"] < 0), "neg_et0")
    flag(df["ndvi_obs"].isna(), "ndvi_gap")   # the gaps reconstruction will fill

    df["is_observed_ndvi"] = df["ndvi_obs"].notna()
    return df


# ----------------------------------------------------------------------------
# 4.  PERSIST  — write curated Parquet (local, or S3 for SageMaker)
# ----------------------------------------------------------------------------
def write_curated(df: pd.DataFrame, dest: str) -> str:
    """dest may be a local path or an s3:// URI. On SageMaker, prefer awswrangler
    so the table is Glue/Athena-queryable and Feature-Store-ready."""
    if dest.startswith("s3://"):
        import awswrangler as wr
        wr.s3.to_parquet(df, path=dest, dataset=True,
                         partition_cols=["field_id"], mode="overwrite_partitions")
    else:
        df.to_parquet(dest, index=False)
    return dest


def ingest_field(spec: FieldSpec, dest: str) -> pd.DataFrame:
    """End-to-end: Sentinel-2 NDVI + weather -> harmonized, QC'd, curated."""
    ndvi = fetch_sentinel_ndvi(spec)
    weather = fetch_weather(spec)
    curated = harmonize_and_qc(spec, ndvi, weather)
    write_curated(curated, dest)
    return curated


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # Example: a field near Toulouse, France, one growing season.
    spec = FieldSpec(field_id="field_fr_001", lon=1.4442, lat=43.6047,
                     start="2024-04-01", end="2024-09-30", buffer_m=100)

    print(f"Ingesting {spec.field_id}  bbox={ [round(b,4) for b in spec.bbox()] }")
    curated = ingest_field(spec, dest="curated_field_fr_001.parquet")

    obs = int(curated["is_observed_ndvi"].sum())
    print(f"  days: {len(curated)}  |  clear NDVI passes: {obs}  "
          f"({1 - obs/len(curated):.0%} to reconstruct)")
    print("  columns:", list(curated.columns))
    print(curated.head(8).to_string(index=False))

    # ---- Feed straight into the reconstruction starter ----
    # from agri_reconstruction_sagemaker_starter import gp_reconstruct
    # curated = curated.rename(columns={})   # already has ndvi_obs, rain, et0
    # recon, gp = gp_reconstruct(curated)

    # ---- SageMaker Processing job launch (uncomment to run at scale) --------
    # from sagemaker.processing import ScriptProcessor
    # proc = ScriptProcessor(image_uri=geospatial_image, role=role,
    #                        instance_type="ml.m5.2xlarge", instance_count=1,
    #                        command=["python3"])
    # proc.run(code="agri_ingestion_sentinel_weather.py",
    #          outputs=[...S3...])   # loop specs across your field inventory
    # ------------------------------------------------------------------------
