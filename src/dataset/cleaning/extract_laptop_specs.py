#!/usr/bin/env python3
"""
Ekstraksi 7 spesifikasi laptop dari kolom `description` CSV memakai Gemini API
dengan fitur:
- Auto-discovery model Gemini yang tersedia di API key akun
- Health check / probe mode (--check-models)
- Auto-failover saat timeout, 429 (RPM/RPD), 503, 404, atau 400 schema error
- Deduplikasi teks deskripsi via SHA-256 + checkpoint incremental (.jsonl)
- Export dua file: extracted_all.csv (audit lengkap) & dataset_clean.csv (siap ML)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Pastikan output terminal Windows aman terhadap karakter non-ASCII
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INPUT_CSV_PATH = "../raw/laptop_olx_raw.csv"
OUTPUT_DIR = "result"

# ==============================================================================
# 1. SKEMA OUTPUT STRUCTURED JSON
# ==============================================================================
class LaptopExtraction(BaseModel):
    id: str
    is_valid_listing: bool
    reject_reason: Optional[str]
    brand: Optional[str]
    cpu_tier: Optional[str]
    cpu_gen: Optional[int]
    ram_gb: Optional[int]
    storage_type: Optional[str]
    storage_gb: Optional[int]
    gpu_tier: Optional[str]


class BatchExtractionResponse(BaseModel):
    items: list[LaptopExtraction]


# ==============================================================================
# 2. SYSTEM PROMPT (ATURAN KETAT + PATOKAN GPU + FEW-SHOT)
# ==============================================================================
SYSTEM_PROMPT = """Anda adalah sistem ekstraksi data spesifikasi laptop bekas Indonesia yang sangat teliti.
Tugas Anda: membaca array JSON berisi daftar {"id": "...", "description": "..."} dan mengekstrak spesifikasi unit laptop YANG BENAR-BENAR TERPASANG saat ini dari teks `description` SAJA.

Kembalikan JSON valid dengan format persis:
{"items": [{"id": "...", "is_valid_listing": true/false, "reject_reason": null/"...", "brand": "..."/null, "cpu_tier": "..."/null, "cpu_gen": int/null, "ram_gb": int/null, "storage_type": "SSD"/"HDD"/null, "storage_gb": int/null, "gpu_tier": "Integrated"/"Entry Dedicated"/"Mid/High Dedicated"/null}]}

=== ATURAN VALIDITAS IKLAN (is_valid_listing) ===
Set `is_valid_listing = false` dan semua atribut spek = `null` jika deskripsi termasuk:
- Iklan terima/beli/cari laptop (WTB), termasuk terima laptop rusak/mati -> reject_reason: "wtb_buy_request"
- Iklan jasa servis, install ulang, sparepart, baterai, charger, tas, atau aksesoris saja -> reject_reason: "service_or_accessory"
- Iklan sewa/rental laptop -> reject_reason: "rental"
- Iklan katalog/banyak unit laptop berbeda spesifikasi dalam 1 deskripsi dengan 1 harga -> reject_reason: "multi_unit_listing"
- Storage utama menggunakan eMMC atau selain SSD/HDD -> reject_reason: "unsupported_storage"
- Bukan iklan jual laptop yang jelas -> reject_reason: "non_laptop_or_unclear"
Jika valid menjual 1 unit/varian laptop, set `is_valid_listing = true` dan `reject_reason = null`.

=== ATURAN ANTI-HALUSINASI (WAJIB) ===
1. DILARANG menebak generasi CPU, kapasitas RAM, atau storage dari nama seri/model laptop jika tidak tertulis eksplisit di teks. Jika tidak tertulis, isi `null`.
2. ABAIKAN teks opsi upgrade ("Up to 16 GB", "Ready Upgrade Up to SSD", "Upgrade Ram To 8 Gb Rp 175.000", "Upgrade Harddisk to 500 GB"). Ambil HANYA spesifikasi bawaan/terpasang saat ini.
3. ABAIKAN teks promosi lain di bagian bawah deskripsi (STB, router, CCTV, Starlink, pompa air, servis kelistrikan, bonus modem/tas).

=== ATURAN NORMALISASI 7 SPESIFIKASI ===
1. `brand` (string | null): Merek laptop utama dengan kapitalisasi rapi (contoh: "HP", "Lenovo", "Asus", "Dell", "Acer", "Apple", "MSI", "Axioo", "Toshiba", "Advan", "Huawei", "Fujitsu", "Dynabook", "Microsoft", "Samsung", "LG", "Zyrex"). Jika tidak disebut -> `null`.
2. `cpu_tier` (string | null): Lini prosesor TANPA awalan "Intel" atau "AMD".
   - Contoh baku: "Core i3", "Core i5", "Core i7", "Core i9", "Core Ultra 5", "Core Ultra 7", "Core Ultra 9", "Ryzen 3", "Ryzen 5", "Ryzen 7", "Ryzen 9", "Celeron", "Pentium", "Athlon", "A4", "A6", "A8", "A9", "A10", "A12", "C-Series", "E-Series", "Xeon", "Core 2 Duo", "Apple Silicon".
   - JANGAN melabeli AMD A4/A6/A8/A9/A10/A12 atau AMD C-xx/E-xx (mis. C-60, E1, E2) sebagai "Athlon".
   - Jika muncul lini prosesor dunia nyata lain, tulis nama bakunya secara konsisten.
   - Jika tidak disebut -> `null`.
3. `cpu_gen` (integer | null): Generasi prosesor sebagai proksi usia.
   - Intel Core i3/i5/i7/i9: skala 1–15 (contoh: "i5 3320M" -> 3, "i7-10750H" -> 10, "i5-1240P" -> 12, "Gen 8" -> 8).
   - Intel Core Ultra: nomor seri generasi (mis. 1xxH/U -> 1, 2xxV/H -> 2).
   - AMD Ryzen: angka ribuannya sebagai skala 1–8 (contoh: "Ryzen 5 5500U" -> 5, "Ryzen 7 7735HS" -> 7).
   - Apple Silicon: M1 -> 1, M2 -> 2, M3 -> 3, M4 -> 4, M5 -> 5.
   - Prosesor TANPA skala generasi jelas (Celeron, Pentium, Athlon, Core 2 Duo, Xeon, Intel N100/N200) -> `null`.
   - Jika hanya tertulis "Core i5" atau "Ryzen 5" tanpa nomor seri / tanpa "Gen X" -> `null`.
4. `ram_gb` (integer | null): Kapasitas RAM terpasang dalam satuan GB (angka saja, mis. 4, 8, 16, 32). Jika tidak tertulis -> `null`.
5. `storage_type` (string | null): HANYA "SSD" atau "HDD".
   - "NVMe", "M.2", "M2", "SATA SSD" dinormalisasi menjadi "SSD".
   - Jika dual storage (ada SSD DAN HDD dalam satu unit), WAJIB ambil "SSD" (dan `storage_gb` ambil kapasitas SSD-nya saja).
   - Jika tidak tertulis -> `null`.
6. `storage_gb` (integer | null): Kapasitas storage (mengikuti unit terpilih pada `storage_type`) dalam satuan GB.
   - Konversi TB biner: 1 TB = 1024 (BUKAN 1000), 2 TB = 2048 (BUKAN 2000), 4 TB = 4096 (BUKAN 4000), 0.5 TB = 512.
   - Nilai GB biasa tetap angkanya (128, 256, 320, 500, 512, 1000).
   - Jika tidak tertulis -> `null`.
7. `gpu_tier` (string | null): Untuk listing valid (`is_valid_listing = true`), HANYA pilih salah satu dari 3 label:
   - "Integrated": jika GPU TIDAK tertulis di teks (default), atau Intel HD/UHD/Iris/Iris Xe/Arc terintegrasi, AMD Radeon Vega/610M/660M/680M/740M/760M/780M bawaan APU, atau GPU bawaan Apple Silicon M1–M5.
   - "Entry Dedicated": NVIDIA GeForce GT (GT 610M–840M, 920M–940MX), MX (MX110–MX570), Quadro entry lama (K620M, M500M–M1000M, P500/P520, T500/T550); AMD Radeon diskrit entry (R5/R7 M-series, 520/530/535/540/625).
   - "Mid/High Dedicated": NVIDIA GeForce GTX (850M–980M, 1050–1080, 1650–1660 Ti), RTX (2050–5090), Quadro/RTX A-series menengah-tinggi (P1000+, T1000+, RTX A1000+); AMD Radeon RX mobile (RX 560X, 5500M–7700S).
   - Jika laptop punya dual GPU (integrated + dedicated), pilih tier dedicated-nya.

=== CONTOH ACUAN (FEW-SHOT) ===
Contoh A:
Input: "Laptop HP Elitebook 8470\nCore i5 3320M Gen 3\nMemory : 4 GB DDR3 Up to 16 GB\nHarddisk : 320 GB Ready Upgrade Up to SSD 1 TB\nUpgrade Ram To 8 Gb Rp. 175.000\nTersedia Paket STB & Router Starlink."
Output: {"is_valid_listing": true, "reject_reason": null, "brand": "HP", "cpu_tier": "Core i5", "cpu_gen": 3, "ram_gb": 4, "storage_type": "HDD", "storage_gb": 320, "gpu_tier": "Integrated"}

Contoh B:
Input: "Dijual Laptop HP Notebook 1000 , Intel Core I3 , Ram 6 GB , kondisi mulus , Battery harus ganti hanya 350 rb."
Output: {"is_valid_listing": true, "reject_reason": null, "brand": "HP", "cpu_tier": "Core i3", "cpu_gen": null, "ram_gb": 6, "storage_type": null, "storage_gb": null, "gpu_tier": "Integrated"}

Contoh C:
Input: "Punya laptop rusak/mati? Kami Terima/beli laptop rusak, error atau mati total sekalipun. Diutamakan layar 14 inch."
Output: {"is_valid_listing": false, "reject_reason": "wtb_buy_request", "brand": null, "cpu_tier": null, "cpu_gen": null, "ram_gb": null, "storage_type": null, "storage_gb": null, "gpu_tier": null}

Contoh D:
Input: "Asus ROG Zephyrus, AMD Ryzen 7 5800HS, RAM 16GB, SSD NVMe 512GB + HDD 1TB, RTX 3060 6GB."
Output: {"is_valid_listing": true, "reject_reason": null, "brand": "Asus", "cpu_tier": "Ryzen 7", "cpu_gen": 5, "ram_gb": 16, "storage_type": "SSD", "storage_gb": 512, "gpu_tier": "Mid/High Dedicated"}

Contoh E:
Input: "MacBook Air 13 inch Apple M2, RAM 8 GB, SSD 1 TB, mulus fullset."
Output: {"is_valid_listing": true, "reject_reason": null, "brand": "Apple", "cpu_tier": "Apple Silicon", "cpu_gen": 2, "ram_gb": 8, "storage_type": "SSD", "storage_gb": 1024, "gpu_tier": "Integrated"}

Pastikan setiap `id` di input muncul tepat satu kali pada array `items` di output."""


# ==============================================================================
# 3. KONFIGURASI VALIDASI & DISCOVERY MODEL
# ==============================================================================
EXCLUDE_MODEL_KEYWORDS = (
    "embedding",
    "imagen",
    "veo",
    "lyria",
    "tts",
    "audio",
    "live",
    "robotics",
    "computer-use",
    "deep-research",
    "aqa",
    "transcribe",
    "-image",
    "nano-banana",
)

VALID_GPU_TIERS = {
    "integrated": "Integrated",
    "entry dedicated": "Entry Dedicated",
    "mid/high dedicated": "Mid/High Dedicated",
}

VALID_STORAGE_TYPES = {
    "SSD": "SSD",
    "HDD": "HDD",
    "NVME": "SSD",
    "M.2": "SSD",
    "M2": "SSD",
    "SATA SSD": "SSD",
}

NON_GEN_CPU_PREFIXES = (
    "celeron", "pentium", "athlon", "core 2", "xeon",
    "a4", "a6", "a8", "a9", "a10", "a12",
    "c-series", "e-series", "e1", "e2", "amd c", "amd e",
    "intel n",
)

SPECS_FIELDS = (
    "brand",
    "cpu_tier",
    "cpu_gen",
    "ram_gb",
    "storage_type",
    "storage_gb",
    "gpu_tier",
)


def normalize_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def parse_json_loose(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def clean_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if pd.isna(val):
            return None
        return int(round(val))
    s = str(val).strip()
    m = re.search(r"\d+", s)
    return int(m.group(0)) if m else None


def normalize_record(item: LaptopExtraction, raw_desc: str = "") -> dict[str, Any]:
    is_valid = bool(item.is_valid_listing)
    reject_reason = (item.reject_reason or "").strip() or None

    if not is_valid:
        return {
            "is_valid_listing": False,
            "reject_reason": reject_reason or "rejected_by_llm",
            "brand": None,
            "cpu_tier": None,
            "cpu_gen": None,
            "ram_gb": None,
            "storage_type": None,
            "storage_gb": None,
            "gpu_tier": None,
            "review_flag": "",
        }

    brand = (item.brand or "").strip() or None
    cpu_tier = (item.cpu_tier or "").strip() or None
    cpu_gen = clean_int(item.cpu_gen)
    ram_gb = clean_int(item.ram_gb)
    storage_gb = clean_int(item.storage_gb)
    if storage_gb == 1000 and re.search(r"\b1\s*tb\b", raw_desc, re.IGNORECASE):
        storage_gb = 1024
    elif storage_gb == 2000 and re.search(r"\b2\s*tb\b", raw_desc, re.IGNORECASE):
        storage_gb = 2048
    elif storage_gb == 4000 and re.search(r"\b4\s*tb\b", raw_desc, re.IGNORECASE):
        storage_gb = 4096
    elif storage_gb == 500 and re.search(r"\b0[.,]5\s*tb\b", raw_desc, re.IGNORECASE):
        storage_gb = 512

    # Normalisasi storage_type
    storage_type_raw = (item.storage_type or "").strip().upper()
    storage_type: Optional[str] = None
    if storage_type_raw:
        if storage_type_raw in VALID_STORAGE_TYPES:
            storage_type = VALID_STORAGE_TYPES[storage_type_raw]
        elif "EMMC" in storage_type_raw:
            return {
                "is_valid_listing": False,
                "reject_reason": "unsupported_storage_emmc",
                "brand": None,
                "cpu_tier": None,
                "cpu_gen": None,
                "ram_gb": None,
                "storage_type": None,
                "storage_gb": None,
                "gpu_tier": None,
                "review_flag": "",
            }
        else:
            return {
                "is_valid_listing": False,
                "reject_reason": f"unsupported_storage:{storage_type_raw}",
                "brand": None,
                "cpu_tier": None,
                "cpu_gen": None,
                "ram_gb": None,
                "storage_type": None,
                "storage_gb": None,
                "gpu_tier": None,
                "review_flag": "",
            }

    # Normalisasi gpu_tier (default Integrated jika valid & kosong)
    gpu_raw = (item.gpu_tier or "").strip().lower()
    if not gpu_raw:
        gpu_tier = "Integrated"
    elif gpu_raw in VALID_GPU_TIERS:
        gpu_tier = VALID_GPU_TIERS[gpu_raw]
    else:
        return {
            "is_valid_listing": False,
            "reject_reason": f"invalid_gpu_tier:{item.gpu_tier}",
            "brand": None,
            "cpu_tier": None,
            "cpu_gen": None,
            "ram_gb": None,
            "storage_type": None,
            "storage_gb": None,
            "gpu_tier": None,
            "review_flag": "",
        }

    # Guard skala generasi CPU & anomali angka
    flags: list[str] = []
    if cpu_tier and any(cpu_tier.lower().startswith(p) for p in NON_GEN_CPU_PREFIXES):
        cpu_gen = None
    elif cpu_gen is not None and not (1 <= cpu_gen <= 15):
        flags.append(f"bad_cpu_gen:{cpu_gen}")
        cpu_gen = None

    if ram_gb is not None and not (1 <= ram_gb <= 128):
        flags.append(f"suspect_ram:{ram_gb}")

    if storage_gb is not None and not (16 <= storage_gb <= 8192):
        flags.append(f"suspect_storage:{storage_gb}")

    return {
        "is_valid_listing": True,
        "reject_reason": None,
        "brand": brand,
        "cpu_tier": cpu_tier,
        "cpu_gen": cpu_gen,
        "ram_gb": ram_gb,
        "storage_type": storage_type,
        "storage_gb": storage_gb,
        "gpu_tier": gpu_tier,
        "review_flag": ";".join(flags),
    }


# ==============================================================================
# 4. AUTO-DISCOVERY & MODEL ROUTER (FAILOVER + COOLDOWN)
# ==============================================================================
def model_priority_key(model_id: str) -> tuple:
    low = model_id.lower()
    if "flash-lite" in low:
        tier = 0
    elif "flash" in low:
        tier = 1
    elif "pro" in low:
        tier = 3
    else:
        tier = 2

    is_preview = 1 if any(k in low for k in ("preview", "exp")) else 0
    ver = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
    major = int(ver.group(1)) if ver else 0
    minor = int(ver.group(2)) if (ver and ver.group(2)) else 0
    return (tier, is_preview, -major, -minor, low)


def discover_models(client: genai.Client) -> list[str]:
    candidates: list[str] = []
    for m in client.models.list():
        raw_name = getattr(m, "name", "") or ""
        model_id = raw_name.removeprefix("models/")
        low = model_id.lower()

        if not low.startswith("gemini-"):
            continue
        if any(kw in low for kw in EXCLUDE_MODEL_KEYWORDS):
            continue

        actions = (
            getattr(m, "supported_actions", None)
            or getattr(m, "supported_generation_methods", None)
            or []
        )
        if actions and not any("generatecontent" in str(a).lower() for a in actions):
            continue

        candidates.append(model_id)

    unique_sorted = sorted(set(candidates), key=model_priority_key)
    return unique_sorted


@dataclass
class ModelState:
    model_id: str
    dead: bool = False
    supports_schema: bool = True
    cooldown_until: float = 0.0
    consecutive_errors: int = 0
    dead_reason: str = ""


class ModelRouter:
    def __init__(self, model_ids: list[str]) -> None:
        self.states: dict[str, ModelState] = {mid: ModelState(mid) for mid in model_ids}
        self.order: list[str] = list(model_ids)
        self.cursor: int = 0

    def next_available(self) -> tuple[Optional[ModelState], float]:
        now = time.monotonic()
        alive = [self.states[mid] for mid in self.order if not self.states[mid].dead]
        if not alive:
            return None, -1.0  # Semua model dead

        for offset in range(len(self.order)):
            idx = (self.cursor + offset) % len(self.order)
            st = self.states[self.order[idx]]
            if not st.dead and st.cooldown_until <= now:
                self.cursor = idx
                return st, 0.0

        min_wait = min(st.cooldown_until - now for st in alive)
        return None, max(1.0, min_wait)

    def advance_cursor(self) -> None:
        if self.order:
            self.cursor = (self.cursor + 1) % len(self.order)

    def mark_success(self, st: ModelState) -> None:
        st.consecutive_errors = 0

    def mark_timeout(self, st: ModelState, seconds: float = 120.0) -> None:
        st.consecutive_errors += 1
        st.cooldown_until = time.monotonic() + seconds
        self.advance_cursor()

    def mark_parse_failure(self, st: ModelState, seconds: float = 60.0) -> None:
        st.consecutive_errors += 1
        st.cooldown_until = time.monotonic() + seconds
        self.advance_cursor()

    def handle_api_error(self, st: ModelState, exc: Exception) -> str:
        """
        Return: "fatal_auth" | "retry_same" | "rotate"
        """
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        msg = str(exc)
        low = msg.lower()
        st.consecutive_errors += 1

        if (
            code == 401
            or "api_key_invalid" in low
            or "invalid api key" in low
            or "api key not valid" in low
        ):
            return "fatal_auth"

        if code == 404 or "not_found" in low or "is not found" in low or "no longer available" in low:
            st.dead = True
            st.dead_reason = f"404/unavailable: {msg[:140]}"
            self.advance_cursor()
            return "rotate"

        if code == 403 or "permission_denied" in low:
            st.dead = True
            st.dead_reason = f"403/denied: {msg[:140]}"
            self.advance_cursor()
            return "rotate"

        if code == 400 or "invalid_argument" in low:
            if st.supports_schema and any(
                k in low for k in ("schema", "response_schema", "structured", "json mode", "not supported")
            ):
                st.supports_schema = False
                st.consecutive_errors -= 1
                print(f"    [INFO] {st.model_id}: fallback ke JSON mode tanpa response_schema.")
                return "retry_same"
            st.dead = True
            st.dead_reason = f"400/bad_request: {msg[:140]}"
            self.advance_cursor()
            return "rotate"

        if code == 429 or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
            is_daily = any(
                k in low for k in ("perday", "per day", "daily", "requests per day", "per_day")
            )
            wait = 3600.0 if is_daily else 90.0
            label = "kuota harian (cooldown 1 jam)" if is_daily else "rate limit RPM/TPM (cooldown 90 dtk)"
            print(f"    [429] {st.model_id}: {label}, pindah model.")
            st.cooldown_until = time.monotonic() + wait
            self.advance_cursor()
            return "rotate"

        if code in (500, 502, 503, 504) or any(
            k in low for k in ("unavailable", "overloaded", "deadline_exceeded", "timed out", "connection")
        ):
            print(f"    [ERR] {st.model_id}: server sibuk/jaringan ({code or 'net'}), cooldown 90 dtk.")
            st.cooldown_until = time.monotonic() + 90.0
            self.advance_cursor()
            return "rotate"

        st.cooldown_until = time.monotonic() + 60.0
        self.advance_cursor()
        return "rotate"


def invoke_gemini(
    client: genai.Client,
    model_id: str,
    prompt_payload: str,
    use_schema: bool,
) -> str:
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": 0.0,
        "response_mime_type": "application/json",
    }
    if use_schema:
        cfg_kwargs["response_schema"] = BatchExtractionResponse

    response = client.models.generate_content(
        model=model_id,
        contents=prompt_payload,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    text = getattr(response, "text", None)
    if not text:
        candidates = getattr(response, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", "unknown") if candidates else "no_candidates"
        raise ValueError(f"Respons kosong dari model (finish_reason={finish})")
    return text


def call_with_timeout(
    executor: ThreadPoolExecutor,
    timeout_s: float,
    client: genai.Client,
    model_id: str,
    prompt_payload: str,
    use_schema: bool,
) -> str:
    future = executor.submit(invoke_gemini, client, model_id, prompt_payload, use_schema)
    return future.result(timeout=timeout_s)


# ==============================================================================
# 5. PROBE / CEK MODEL (--check-models)
# ==============================================================================
def run_model_probe(client: genai.Client, models: list[str], timeout_s: float) -> None:
    print(f"\nDitemukan {len(models)} kandidat model Gemini. Mulai uji ping (timeout {timeout_s:.0f}s)...")
    sample_payload = json.dumps(
        [{"id": "r0", "description": "Laptop Asus VivoBook, Intel Core i5 1135G7, RAM 8 GB, SSD 512 GB."}],
        ensure_ascii=False,
    )
    executor = ThreadPoolExecutor(max_workers=2)
    working: list[tuple[str, float, str]] = []
    try:
        for mid in models:
            t0 = time.monotonic()
            mode_used = "schema"
            try:
                raw = call_with_timeout(executor, timeout_s, client, mid, sample_payload, True)
                BatchExtractionResponse.model_validate(parse_json_loose(raw))
                dt = time.monotonic() - t0
                working.append((mid, dt, mode_used))
                print(f"  [OK]    {mid:<38} | {dt:5.2f}s | {mode_used}")
            except Exception as exc:
                low = str(exc).lower()
                if "schema" in low or "invalid_argument" in low:
                    try:
                        mode_used = "json_only"
                        raw = call_with_timeout(executor, timeout_s, client, mid, sample_payload, False)
                        BatchExtractionResponse.model_validate(parse_json_loose(raw))
                        dt = time.monotonic() - t0
                        working.append((mid, dt, mode_used))
                        print(f"  [OK]    {mid:<38} | {dt:5.2f}s | {mode_used}")
                        continue
                    except Exception as exc2:
                        exc = exc2
                dt = time.monotonic() - t0
                short = re.sub(r"\s+", " ", str(exc))[:85]
                print(f"  [FAIL]  {mid:<38} | {dt:5.2f}s | {short}")
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    print("\n=== Ringkasan Model Aktif yang Lolos Uji ===")
    if not working:
        print("Belum ada model yang lolos uji (cek API key, kuota, atau koneksi internet).")
    else:
        for mid, dt, mode in working:
            print(f"  - {mid} ({dt:.2f}s, mode={mode})")
        print(
            "\nKamu bisa langsung jalankan ekstraksi tanpa --models (otomatis urut), "
            "atau kunci pilihan lewat: --models " + ",".join(m for m, _, _ in working[:4])
        )


# ==============================================================================
# 6. CHECKPOINT & EXPORT CSV
# ==============================================================================
def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                h = rec.get("desc_hash")
                if h and "data" in rec:
                    cache[h] = rec["data"]
            except json.JSONDecodeError:
                continue
    return cache


def append_checkpoint(path: Path, desc_hash: str, data: dict[str, Any], model_used: str) -> None:
    record = {"desc_hash": desc_hash, "model": model_used, "data": data}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def export_outputs(
    df_raw: pd.DataFrame,
    row_hashes: list[str],
    cache: dict[str, dict[str, Any]],
    failed_hashes: set[str],
    out_dir: Path,
) -> None:
    rows_all: list[dict[str, Any]] = []
    for idx, orig in enumerate(df_raw.to_dict(orient="records")):
        h = row_hashes[idx]
        norm_desc = normalize_text(orig.get("description"))
        out_row = dict(orig)
        out_row["desc_hash"] = h

        if not norm_desc:
            out_row["status"] = "extracted"
            out_row["is_valid_listing"] = False
            out_row["reject_reason"] = "empty_description"
            for col in SPECS_FIELDS:
                out_row[col] = None
            out_row["review_flag"] = ""
        elif h in cache:
            out_row["status"] = "extracted"
            out_row.update(cache[h])
        elif h in failed_hashes:
            out_row["status"] = "failed"
            out_row["is_valid_listing"] = False
            out_row["reject_reason"] = "extraction_failed"
            for col in SPECS_FIELDS:
                out_row[col] = None
            out_row["review_flag"] = ""
        else:
            out_row["status"] = "pending"
            out_row["is_valid_listing"] = None
            out_row["reject_reason"] = None
            for col in SPECS_FIELDS:
                out_row[col] = None
            out_row["review_flag"] = ""
        rows_all.append(out_row)

    df_all = pd.DataFrame(rows_all)
    all_path = out_dir / "extracted_all.csv"
    df_all.to_csv(all_path, index=False, encoding="utf-8-sig")

    # Filter dataset_clean.csv (hanya valid + bebas missing core specs + bebas anomaly flag + price valid)
    price_num = pd.to_numeric(df_all["price"], errors="coerce")
    core_cols = ["brand", "cpu_tier", "ram_gb", "storage_type", "storage_gb", "gpu_tier"]
    mask_clean = (
        (df_all["status"] == "extracted")
        & (df_all["is_valid_listing"] == True)  # noqa: E712
        & df_all[core_cols].notna().all(axis=1)
        & (df_all["review_flag"].fillna("") == "")
        & price_num.notna()
        & (price_num > 0)
    )
    clean_cols = [
        "ad_id",
        "brand",
        "cpu_tier",
        "cpu_gen",
        "ram_gb",
        "storage_type",
        "storage_gb",
        "gpu_tier",
        "price",
        "city",
        "province",
        "created_at",
    ]
    existing_clean_cols = [c for c in clean_cols if c in df_all.columns]
    df_clean = df_all.loc[mask_clean, existing_clean_cols].copy()
    df_clean["price"] = price_num.loc[mask_clean].astype(int)
    clean_path = out_dir / "dataset_clean.csv"
    df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")

    # Ringkasan laporan
    status_counts = df_all["status"].value_counts().to_dict()
    reject_counts = Counter(
        r for r in df_all.loc[df_all["is_valid_listing"] == False, "reject_reason"].dropna()  # noqa: E712
    )
    cpu_gen_null_clean = int(df_clean["cpu_gen"].isna().sum()) if len(df_clean) else 0
    tiered_mask = df_clean["cpu_tier"].fillna("").str.lower().str.startswith(
        ("core i", "core ultra", "ryzen", "apple silicon")
    )
    cpu_gen_null_tiered = int((df_clean["cpu_gen"].isna() & tiered_mask).sum()) if len(df_clean) else 0

    print("\n================ RINGKASAN OUTPUT ================")
    print(f"Total baris CSV mentah : {len(df_all)}")
    print(f"Status ekstraksi       : {status_counts}")
    print(f"Baris di dataset_clean : {len(df_clean)}")
    print(f"  - cpu_gen null total di clean (termasuk Celeron/Pentium/dll): {cpu_gen_null_clean}")
    print(f"  - cpu_gen null khusus Core/Ryzen/Apple Silicon              : {cpu_gen_null_tiered}")
    if reject_counts:
        print(f"Alasan penolakan (top) : {dict(reject_counts.most_common(10))}")
    print(f"Audit lengkap          : {all_path}")
    print(f"Dataset siap ML        : {clean_path}")
    print("==================================================")


# ==============================================================================
# 7. MAIN
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Ekstraksi 7 spesifikasi laptop dari description CSV pakai Gemini API")
    parser.add_argument("--input", default=INPUT_CSV_PATH, help="Path ke CSV mentah")
    parser.add_argument("--out-dir", default=OUTPUT_DIR, help="Folder output & checkpoint")
    parser.add_argument("--batch-size", type=int, default=12, help="Jumlah deskripsi unik per request")
    parser.add_argument("--delay", type=float, default=5.0, help="Jeda detik antar request")
    parser.add_argument("--timeout", type=float, default=60.0, help="Batas tunggu per request sebelum ganti model")
    parser.add_argument("--max-chars", type=int, default=3500, help="Batas karakter per description untuk jaga TPM")
    parser.add_argument("--models", default="", help="Override daftar model dipisah koma (opsional)")
    parser.add_argument("--limit", type=int, default=0, help="Uji coba pada N deskripsi unik pertama saja (0 = semua)")
    parser.add_argument("--check-models", action="store_true", help="Cek model aktif + uji ping JSON lalu keluar")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] Environment variable GEMINI_API_KEY belum diset.")
        print("Contoh (Git Bash): export GEMINI_API_KEY='isi_api_key_kamu'")
        print("Atau buat file .env berisi: GEMINI_API_KEY=isi_api_key_kamu")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if args.models.strip():
        candidate_models = [m.strip().removeprefix("models/") for m in args.models.split(",") if m.strip()]
    else:
        print("Mencari daftar model Gemini aktif dari akunmu...")
        candidate_models = discover_models(client)

    if not candidate_models:
        print("[ERROR] Tidak ada model Gemini yang terdeteksi pada API key ini.")
        sys.exit(1)

    if args.check_models:
        run_model_probe(client, candidate_models, min(args.timeout, 30.0))
        return

    print(f"Urutan prioritas model ({len(candidate_models)} kandidat):")
    for i, mid in enumerate(candidate_models, 1):
        print(f"  {i}. {mid}")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] File input tidak ditemukan: {input_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoint_hashes.jsonl"

    df_raw = pd.read_csv(input_path, encoding="utf-8-sig", dtype=str)
    df_raw.columns = df_raw.columns.str.strip()
    if "description" not in df_raw.columns or "ad_id" not in df_raw.columns:
        print(f"[ERROR] Kolom wajib 'ad_id' dan 'description' tidak ditemukan. Kolom ada: {list(df_raw.columns)}")
        sys.exit(1)
    df_raw["ad_id"] = df_raw["ad_id"].str.strip()

    # Deduplikasi deskripsi dengan SHA-256
    row_hashes: list[str] = []
    unique_texts: dict[str, str] = {}
    truncated_count = 0
    empty_count = 0

    for desc in df_raw["description"]:
        norm = normalize_text(desc)
        h = hash_text(norm)
        row_hashes.append(h)
        if not norm:
            empty_count += 1
            continue
        if h not in unique_texts:
            if len(norm) > args.max_chars:
                truncated_count += 1
                unique_texts[h] = norm[: args.max_chars]
            else:
                unique_texts[h] = norm

    cache = load_checkpoint(checkpoint_path)
    failed_hashes: set[str] = set()
    pending_hashes = [h for h in unique_texts.keys() if h not in cache]
    if args.limit > 0 and len(pending_hashes) > args.limit:
        step = len(pending_hashes) / args.limit
        pending_hashes = [pending_hashes[int(i * step)] for i in range(args.limit)]

    print(
        f"\nCSV: {len(df_raw)} baris | Kosong: {empty_count} | Deskripsi unik: {len(unique_texts)} | "
        f"Terpotong >{args.max_chars} char: {truncated_count}"
    )
    print(f"Sudah ada di checkpoint: {len(cache)} | Antrean kali ini: {len(pending_hashes)}")

    if not pending_hashes:
        export_outputs(df_raw, row_hashes, cache, failed_hashes, out_dir)
        return

    queue: deque[list[tuple[str, str]]] = deque()
    for i in range(0, len(pending_hashes), max(1, args.batch_size)):
        chunk = pending_hashes[i : i + max(1, args.batch_size)]
        queue.append([(h, unique_texts[h]) for h in chunk])

    router = ModelRouter(candidate_models)
    item_retries: Counter[str] = Counter()
    batch_parse_fails: Counter[tuple[str, ...]] = Counter()
    executor = ThreadPoolExecutor(max_workers=4)

    total_to_process = len(pending_hashes)
    processed_now = 0
    req_count = 0

    try:
        while queue:
            st, wait_s = router.next_available()
            if st is None:
                if wait_s < 0:
                    print("\n[STOP] Semua model berstatus nonaktif/tidak bisa dipakai:")
                    for m in router.states.values():
                        print(f"  - {m.model_id}: {m.dead_reason}")
                    break
                if wait_s > 180:
                    print(
                        f"\n[STOP] Semua model sedang cooldown lama (~{wait_s/60:.1f} menit, "
                        "kemungkinan kuota harian habis). Progress sudah aman di checkpoint — "
                        "jalankan ulang nanti untuk melanjutkan sisa baris."
                    )
                    break
                print(f"  [WAIT] Semua model cooldown, menunggu {wait_s:.0f} detik...")
                time.sleep(wait_s + 2.0)
                continue

            batch = queue.popleft()
            batch_key = tuple(h for h, _ in batch)
            id_to_hash = {f"r{i}": h for i, (h, _) in enumerate(batch)}
            payload_list = [{"id": f"r{i}", "description": text} for i, (_, text) in enumerate(batch)]
            payload_str = json.dumps(payload_list, ensure_ascii=False)

            req_count += 1
            print(
                f"[Req #{req_count}] model={st.model_id} (schema={st.supports_schema}) | "
                f"batch={len(batch)} | sisa_antrean={len(queue) + 1} | selesai={processed_now}/{total_to_process}"
            )

            try:
                raw_text = call_with_timeout(
                    executor, args.timeout, client, st.model_id, payload_str, st.supports_schema
                )
                parsed = BatchExtractionResponse.model_validate(parse_json_loose(raw_text))
                router.mark_success(st)

                matched_hashes: set[str] = set()
                for item in parsed.items:
                    if item.id not in id_to_hash:
                        continue
                    h = id_to_hash[item.id]
                    if h in cache or h in matched_hashes:
                        continue
                    norm_data = normalize_record(item, unique_texts[h])
                    append_checkpoint(checkpoint_path, h, norm_data, st.model_id)
                    cache[h] = norm_data
                    matched_hashes.add(h)
                    processed_now += 1

                # Masukkan ulang item yang terlewat oleh LLM
                missing = [(h, t) for h, t in batch if h not in matched_hashes]
                if missing:
                    retry_bucket: list[tuple[str, str]] = []
                    for h, t in missing:
                        item_retries[h] += 1
                        if item_retries[h] <= 3:
                            retry_bucket.append((h, t))
                        else:
                            failed_hashes.add(h)
                            print(f"    [FAIL] Item hash={h} terlewat >3x, ditandai failed.")
                    if retry_bucket:
                        print(f"    [RETRY] {len(retry_bucket)} item terlewat di respons, dikembalikan ke antrean.")
                        queue.appendleft(retry_bucket)

                if queue and args.delay > 0:
                    time.sleep(args.delay)

            except FuturesTimeoutError:
                print(f"    [TIMEOUT] {st.model_id} tidak merespons >{args.timeout:.0f}s, ganti model.")
                router.mark_timeout(st, seconds=120.0)
                queue.appendleft(batch)

            except (json.JSONDecodeError, ValueError) as exc:
                batch_parse_fails[batch_key] += 1
                print(f"    [PARSE ERR] {st.model_id}: {str(exc)[:100]}")
                if batch_parse_fails[batch_key] >= 2 and len(batch) > 1:
                    mid = len(batch) // 2
                    print(f"    [SPLIT] Membelah batch {len(batch)} -> {mid} + {len(batch) - mid}.")
                    queue.appendleft(batch[mid:])
                    queue.appendleft(batch[:mid])
                elif batch_parse_fails[batch_key] >= 4:
                    for h, _ in batch:
                        failed_hashes.add(h)
                        print(f"    [FAIL] Batch 1-item gagal parse 4x (hash={h}).")
                else:
                    router.mark_parse_failure(st, seconds=60.0)
                    queue.appendleft(batch)

            except Exception as exc:
                action = router.handle_api_error(st, exc)
                if action == "fatal_auth":
                    print(f"\n[FATAL] API Key tidak valid atau ditolak: {exc}")
                    queue.appendleft(batch)
                    break
                queue.appendleft(batch)
                if action == "rotate":
                    time.sleep(2.0)

    except KeyboardInterrupt:
        print("\n[PAUSE] Dihentikan manual (Ctrl+C). Checkpoint tersimpan, mengekspor hasil sementara...")
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        export_outputs(df_raw, row_hashes, cache, failed_hashes, out_dir)


if __name__ == "__main__":
    main()