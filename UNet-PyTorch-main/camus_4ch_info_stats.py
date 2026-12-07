

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_TESTING_DATA_ROOT = r"C:\Users\Ivanković\Desktop\Zavrsni Rad\testing_data"


def _parse_kv_lines(text: str) -> dict[str, str]:
    """Parsira tipičan CAMUS info.cfg: linije Key: value ili key = value."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if ":" in line:
            key, _, val = line.partition(":")
        elif "=" in line:
            key, _, val = line.partition("=")
        else:
            continue
        key, val = key.strip(), val.strip()
        if key:
            out[key] = val
    return out


def parse_info_cfg(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return _parse_kv_lines(text)


def _norm_key(k: str) -> str:
    return re.sub(r"\s+", "_", k.strip().lower())


def _find_age(data: dict[str, str]) -> int | None:
    for cand in ("age", "patient_age", "years"):
        for k, v in data.items():
            if _norm_key(k) == cand:
                m = re.search(r"(\d+)", v)
                if m:
                    return int(m.group(1))
    for k, v in data.items():
        if "age" in _norm_key(k):
            m = re.search(r"(\d+)", v)
            if m:
                return int(m.group(1))
    return None


def _find_sex(data: dict[str, str]) -> str | None:
    for k, v in data.items():
        nk = _norm_key(k)
        if nk in ("sex", "gender", "patient_sex"):
            v2 = v.strip().upper()
            if v2 in ("M", "MALE", "H"):
                return "M"
            if v2 in ("F", "FEMALE", "W"):
                return "F"
            if v2.startswith("M"):
                return "M"
            if v2.startswith("F"):
                return "F"
    return None


def _is_4ch_quality_key(key: str, cfg_is_4ch_file: bool) -> bool:
    """Kvaliteta slike: u dedicated info_4CH.cfg često nema '4CH' u samom ključu."""
    nk = _norm_key(key)
    has_quality = "quality" in nk or "imagequality" in nk.replace("_", "")
    if not has_quality:
        return False
    if cfg_is_4ch_file:
        # Ispusti eksplicitno 2CH polja ako postoje u istom fileu.
        if "2ch" in nk or "a2c" in nk:
            return False
        return True
    if "4ch" not in nk and "a4c" not in nk and "apical_4" not in nk:
        return False
    return True


def _find_4ch_quality_fields(data: dict[str, str], cfg_is_4ch_file: bool) -> dict[str, str]:
    q: dict[str, str] = {}
    for k, v in data.items():
        if _is_4ch_quality_key(k, cfg_is_4ch_file):
            q[k] = v.strip()
    return q


def _resolve_patient_cfg(pdir: Path) -> Path | None:
    candidates = [
        pdir / "info_4CH.cfg",
        pdir / "info_4ch.cfg",
        pdir / "INFO_4CH.cfg",
        pdir / "info.cfg",
    ]
    for c in candidates:
        if c.is_file():
            return c
    try:
        for f in pdir.iterdir():
            if not f.is_file():
                continue
            low = f.name.lower()
            if low.startswith("info") and "4ch" in low and low.endswith(".cfg"):
                return f
    except OSError:
        pass
    return None


def _cfg_file_is_dedicated_4ch(cfg: Path) -> bool:
    low = cfg.name.lower()
    return "4ch" in low


def iter_patient_folders(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    subs = [p for p in root.iterdir() if p.is_dir()]
    subs.sort(key=lambda p: p.name)
    return subs


def main() -> None:
    ap = argparse.ArgumentParser(description="CAMUS 4CH info_4CH.cfg statistika")
    ap.add_argument(
        "--root",
        type=str,
        default=DEFAULT_TESTING_DATA_ROOT,
        help=f"Korijenski folder s patient0001, patient0002, ... (zadano: {DEFAULT_TESTING_DATA_ROOT})",
    )
    ap.add_argument(
        "--csv",
        type=str,
        default="",
        help="Opcionalno: putanja za CSV izvoz po pacijentu",
    )
    args = ap.parse_args()
    root = Path(args.root)

    rows: list[dict[str, Any]] = []
    ages_m: list[int] = []
    ages_f: list[int] = []
    ages_all: list[int] = []
    n_m = n_f = n_unknown_sex = 0
    n_no_cfg = 0

    for pdir in iter_patient_folders(root):
        cfg = _resolve_patient_cfg(pdir)
        if cfg is None:
            n_no_cfg += 1
            rows.append(
                {
                    "patient": pdir.name,
                    "age": "",
                    "sex": "",
                    "4ch_quality": "",
                    "error": "missing info_4CH.cfg (or info.cfg)",
                }
            )
            continue
        try:
            data = parse_info_cfg(cfg)
        except OSError as e:
            rows.append(
                {
                    "patient": pdir.name,
                    "age": "",
                    "sex": "",
                    "4ch_quality": "",
                    "error": str(e),
                }
            )
            continue

        age = _find_age(data)
        sex = _find_sex(data)
        q4 = _find_4ch_quality_fields(data, _cfg_file_is_dedicated_4ch(cfg))

        if sex == "M":
            n_m += 1
            if age is not None:
                ages_m.append(age)
        elif sex == "F":
            n_f += 1
            if age is not None:
                ages_f.append(age)
        else:
            n_unknown_sex += 1

        if age is not None:
            ages_all.append(age)

        if q4:
            qual_str = "; ".join(f"{k}={v}" for k, v in sorted(q4.items()))
        else:
            qual_str = ""

        rows.append(
            {
                "patient": pdir.name,
                "age": age if age is not None else "",
                "sex": sex if sex is not None else "",
                "4ch_quality": qual_str,
                "error": "",
            }
        )

    n_patients = len(rows)
    if ages_all:
        amin, amax = min(ages_all), max(ages_all)
        mean_age = sum(ages_all) / len(ages_all)
    else:
        amin = amax = None
        mean_age = None

    print("=== CAMUS 4CH (iz info_4CH.cfg) ===")
    print(f"Root: {root}")
    print(f"Broj mapa pacijenata: {n_patients}")
    print(f"  Muški:   {n_m}")
    print(f"  Ženski:  {n_f}")
    print(f"  Spol nepoznat: {n_unknown_sex}")
    if n_no_cfg:
        print(f"  Bez info_4CH.cfg / info.cfg: {n_no_cfg}")
    if ages_all and amin is not None and amax is not None and mean_age is not None:
        print(f"Godine (uzorci s poznatom dobi): N={len(ages_all)}")
        print(f"  Raspon: {amin} – {amax}")
        print(f"  Prosjek: {mean_age:.2f}")
        if ages_m:
            print(f"  Prosjek (M): {sum(ages_m)/len(ages_m):.2f}  (N={len(ages_m)})")
        if ages_f:
            print(f"  Prosjek (F): {sum(ages_f)/len(ages_f):.2f}  (N={len(ages_f)})")
    else:
        print("Godine: nema valjanih vrijednosti ili nije pronađeno polje Age.")

    print("\n--- Po pacijentu (4CH kvaliteta, ako je u cfg) ---")
    for r in rows:
        if r.get("error"):
            print(f"{r['patient']}: ERROR {r['error']}")
        else:
            q = r["4ch_quality"] or "(nema 4CH quality ključeva — provjeri nazive u info.cfg)"
            print(f"{r['patient']}: sex={r['sex'] or '?'}, age={r['age'] or '?'}, {q}")

    if args.csv:
        out_path = Path(args.csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["patient", "age", "sex", "4ch_quality", "error"]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"\nCSV spremljena: {out_path.resolve()}")


if __name__ == "__main__":
    main()
