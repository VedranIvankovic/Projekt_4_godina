"""
degradacije.py - generator nepreciznih (degradiranih) maski za CAMUS skup.

Oznake u CAMUS maskama:
    0 = pozadina, 1 = lijeva klijetka (LV), 2 = miokard (MYO), 3 = lijeva pretklijetka (LA)

Ideja: anotator u stvarnosti crta TRI konture - endokard (rub LV),
epikard (vanjski rub miokarda) i rub LA. Zato se ne degradiraju izravno
oznake 1/2/3, nego te tri "ispunjene" regije:

    endo = LV
    epi  = LV ∪ MYO        (ispunjena regija unutar epikarda)
    la   = LA

Svaka se regija pokvari zasebno, a maska se zatim ponovno složi:
    LA se upiše prvo, preko nje epi (-> MYO), preko toga endo (-> LV).
Tako MYO = epi \\ endo uvijek ostaje "prsten", a preklapanja se
razrješavaju jednoznačno (i broje se, vidi `slozi_masku`).

Vrste degradacije
-----------------
1. "poligon"   - grubi poligon: kontura se zamijeni poligonom s N vrhova
                 (vrhovi ravnomjerno po duljini konture, nasumičan početak).
2. "morfologija" - pomaknuta granica: erozija ili dilatacija za d mm
                 (smjer nasumičan, zasebno za svaku konturu).
3. "lokalni"   - pomaknuta granica lokalnim pomacima: glatko nasumično
                 polje pomaka (najveći pomak = d mm) primijenjeno na regiju.

Razine su zadane u `RAZINE` i mogu se mijenjati.
Sve udaljenosti su u milimetrima, pa se uzima u obzir veličina piksela
(CAMUS pikseli nisu kvadratni ni jednaki među pacijentima).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon as sk_polygon
from skimage.measure import find_contours, label as cc_label

# ---------------------------------------------------------------------------
# Konstante
# ---------------------------------------------------------------------------

LV, MYO, LA = 1, 2, 3
STRUKTURE = {"LV": LV, "MYO": MYO, "LA": LA}

# Razine degradacije (dogovor: dvije razine po vrsti). Slobodno mijenjati.
RAZINE = {
    "poligon": {"blaga": {"n_vrhova": 12}, "jaka": {"n_vrhova": 6}},
    "morfologija": {"blaga": {"d_mm": 1.5}, "jaka": {"d_mm": 3.0}},
    "lokalni": {"blaga": {"d_mm": 2.0, "sigma_mm": 8.0},
                "jaka": {"d_mm": 5.0, "sigma_mm": 8.0}},
}


# ---------------------------------------------------------------------------
# Učitavanje CAMUS podataka (NIfTI verzija, mapa database_nifti)
# ---------------------------------------------------------------------------

def ucitaj_nifti(putanja: str | Path) -> tuple[np.ndarray, tuple[float, float]]:
    """Učita .nii.gz i vrati (polje (H, W), spacing (dy, dx) u mm).

    Koristi SimpleITK ako je instaliran (kao službena CAMUS bilježnica),
    inače nibabel.
    """
    try:
        import SimpleITK as sitk
        img = sitk.ReadImage(str(putanja))
        arr = np.squeeze(sitk.GetArrayFromImage(img))        # (H, W)
        sx, sy = img.GetSpacing()[:2]                        # (x, y)
        return arr, (float(sy), float(sx))
    except ImportError:
        import nibabel as nib
        img = nib.load(str(putanja))
        arr = np.squeeze(np.asarray(img.dataobj)).T          # nibabel daje (x, y) -> (H, W)
        sx, sy = img.header.get_zooms()[:2]
        return arr, (float(sy), float(sx))


def spremi_nifti(maska: np.ndarray, referentna_putanja: str | Path, izlaz: str | Path) -> None:
    """Spremi masku kao .nii.gz s istim metapodacima kao referentna datoteka (treba SimpleITK)."""
    import SimpleITK as sitk
    ref = sitk.ReadImage(str(referentna_putanja))
    out = sitk.GetImageFromArray(maska.astype(np.uint8).reshape(sitk.GetArrayFromImage(ref).shape))
    out.CopyInformation(ref)
    Path(izlaz).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(izlaz))


def procitaj_info(cfg_putanja: str | Path) -> dict:
    """Pročita Info_2CH.cfg / Info_4CH.cfg (redovi oblika 'Kljuc: vrijednost')."""
    info = {}
    for red in Path(cfg_putanja).read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(.*)", red)
        if m:
            info[m.group(1).strip()] = m.group(2).strip()
    return info


def putanje_pacijenta(root: str | Path, pacijent_id: int, pogled: str = "4CH", trenutak: str = "ED") -> dict:
    ime = f"patient{pacijent_id:04d}"
    d = Path(root) / ime
    return {
        "slika": d / f"{ime}_{pogled}_{trenutak}.nii.gz",
        "maska": d / f"{ime}_{pogled}_{trenutak}_gt.nii.gz",
        "info": d / f"Info_{pogled}.cfg",
    }


# ---------------------------------------------------------------------------
# Rastavljanje i slaganje maske
# ---------------------------------------------------------------------------

def rastavi(maska: np.ndarray) -> dict[str, np.ndarray]:
    """Višeklasna maska -> tri ispunjene binarne regije (endo, epi, la)."""
    return {
        "endo": maska == LV,
        "epi": (maska == LV) | (maska == MYO),
        "la": maska == LA,
    }


def slozi_masku(regije: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Tri (degradirane) regije -> višeklasna maska + statistika preklapanja.

    Redoslijed: LA, pa epi (MYO), pa endo (LV) - kasniji prepisuje raniji.
    Vraća i broj piksela u kojima su se regije sukobile:
      - la_epi:   degradirana LA i epi se preklapaju (LA je izgubila te piksele)
      - endo_van: dio endo regije je izvan epi regije (LV "probija" miokard)
    """
    endo, epi, la = regije["endo"], regije["epi"], regije["la"]
    maska = np.zeros(endo.shape, dtype=np.uint8)
    maska[la] = LA
    maska[epi] = MYO
    maska[endo] = LV
    sukobi = {
        "la_epi": int(np.sum(la & (epi | endo))),
        "endo_van": int(np.sum(endo & ~epi)),
    }
    return maska, sukobi


def najveca_komponenta(b: np.ndarray) -> np.ndarray:
    """Zadrži samo najveću povezanu komponentu (degradacija ponekad ostavi mrvice)."""
    if not b.any():
        return b
    lab, n = cc_label(b, return_num=True)
    if n <= 1:
        return b
    velicine = np.bincount(lab.ravel())
    velicine[0] = 0
    return lab == velicine.argmax()


# ---------------------------------------------------------------------------
# Degradacija 1: grubi poligon
# ---------------------------------------------------------------------------

def _segmenti_se_sijeku(p1, p2, p3, p4) -> bool:
    def orij(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return (orij(p1, p2, p3) != orij(p1, p2, p4)) and (orij(p3, p4, p1) != orij(p3, p4, p2))


def poligon_je_jednostavan(vrhovi: np.ndarray) -> bool:
    """True ako se stranice poligona ne sijeku (nema 'leptir' oblika)."""
    n = len(vrhovi)
    rubovi = [(vrhovi[i], vrhovi[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:      # susjedni preko kraja
                continue
            if _segmenti_se_sijeku(*rubovi[i], *rubovi[j]):
                return False
    return True


def grubi_poligon(b: np.ndarray, n_vrhova: int, rng: np.random.Generator,
                  max_pokusaja: int = 20) -> tuple[np.ndarray, dict]:
    """Zamijeni konturu regije poligonom s `n_vrhova` vrhova.

    Vrhovi se biraju ravnomjerno po duljini konture, uz nasumičan početni
    pomak (tako dvije primjene ne daju isti poligon). Ako poligon ispadne
    nevaljan (stranice se sijeku), pokuša se s drugim početkom.
    """
    if not b.any():
        return b.copy(), {"valjan": True, "pokusaja": 0}

    # padding da kontura bude zatvorena i kad regija dodiruje rub slike
    konture = find_contours(np.pad(b, 1).astype(float), 0.5)
    kontura = max(konture, key=len) - 1                       # (K, 2) u (red, stupac)
    segmenti = np.linalg.norm(np.diff(kontura, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(segmenti)])            # duljina luka
    L = s[-1]

    for pokusaj in range(1, max_pokusaja + 1):
        pocetak = rng.uniform(0, L / n_vrhova)
        ciljevi = pocetak + np.arange(n_vrhova) * L / n_vrhova
        vrhovi = np.stack([np.interp(ciljevi, s, kontura[:, 0]),
                           np.interp(ciljevi, s, kontura[:, 1])], axis=1)
        if poligon_je_jednostavan(vrhovi):
            break
    valjan = poligon_je_jednostavan(vrhovi)

    rr, cc = sk_polygon(vrhovi[:, 0], vrhovi[:, 1], shape=b.shape)
    out = np.zeros_like(b, dtype=bool)
    out[rr, cc] = True
    return out, {"valjan": bool(valjan), "pokusaja": pokusaj}


# ---------------------------------------------------------------------------
# Degradacija 2: pomak granice erozijom / dilatacijom
# ---------------------------------------------------------------------------

def pomakni_granicu(b: np.ndarray, d_mm: float, spacing: tuple[float, float],
                    smjer: int) -> np.ndarray:
    """Dilatacija (smjer=+1) ili erozija (smjer=-1) za d_mm milimetara.

    Koristi euklidsku transformaciju udaljenosti s pravim veličinama piksela,
    pa je pomak isti u mm u oba smjera slike.
    """
    if not b.any():
        return b.copy()
    if smjer > 0:
        return ndi.distance_transform_edt(~b, sampling=spacing) <= d_mm
    out = ndi.distance_transform_edt(b, sampling=spacing) > d_mm
    return out if out.any() else b.copy()       # ne dopusti da struktura nestane


# ---------------------------------------------------------------------------
# Degradacija 3: lokalni pomaci (glatko polje pomaka)
# ---------------------------------------------------------------------------

def lokalni_pomak(b: np.ndarray, d_mm: float, sigma_mm: float,
                  spacing: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Deformira regiju glatkim nasumičnim poljem pomaka.

    - sigma_mm: koliko je polje "glatko" (veće = dulji dijelovi granice
      pomiču se zajedno, manje = valovitija granica)
    - d_mm: najveći pomak u polju
    """
    if not b.any():
        return b.copy()
    dy, dx = spacing
    sigma_px = (sigma_mm / dy, sigma_mm / dx)
    polje = np.stack([ndi.gaussian_filter(rng.standard_normal(b.shape), sigma_px) for _ in range(2)])
    norma = np.sqrt(polje[0] ** 2 + polje[1] ** 2).max()
    polje *= d_mm / max(norma, 1e-12)                       # sada u mm, max = d_mm
    redovi, stupci = np.meshgrid(np.arange(b.shape[0]), np.arange(b.shape[1]), indexing="ij")
    koord = [redovi + polje[0] / dy, stupci + polje[1] / dx]
    out = ndi.map_coordinates(b.astype(np.uint8), koord, order=0, mode="constant") > 0
    return out


# ---------------------------------------------------------------------------
# Glavna funkcija
# ---------------------------------------------------------------------------

def degradiraj(maska: np.ndarray, vrsta: str, razina: str, spacing: tuple[float, float],
               rng: np.random.Generator, parametri: dict | None = None) -> tuple[np.ndarray, dict]:
    """Primijeni jednu vrstu i razinu degradacije na višeklasnu CAMUS masku.

    Vraća (degradirana maska, info) gdje info sadrži provjere valjanosti.
    """
    p = parametri or RAZINE[vrsta][razina]
    regije = rastavi(maska)
    nove, info = {}, {"vrsta": vrsta, "razina": razina, "poligon_nevaljan": 0}

    for ime, b in regije.items():
        if vrsta == "poligon":
            out, inf = grubi_poligon(b, p["n_vrhova"], rng)
            info["poligon_nevaljan"] += int(not inf["valjan"])
        elif vrsta == "morfologija":
            smjer = int(rng.choice([-1, 1]))
            info[f"smjer_{ime}"] = smjer
            out = pomakni_granicu(b, p["d_mm"], spacing, smjer)
        elif vrsta == "lokalni":
            out = lokalni_pomak(b, p["d_mm"], p["sigma_mm"], spacing, rng)
        else:
            raise ValueError(f"Nepoznata vrsta degradacije: {vrsta}")
        nove[ime] = najveca_komponenta(out)

    deg, sukobi = slozi_masku(nove)
    info.update(sukobi)
    # Provjera: postoji li i dalje svaka struktura koja je postojala u izvorniku
    for s, oznaka in STRUKTURE.items():
        info[f"nestala_{s}"] = int((maska == oznaka).any() and not (deg == oznaka).any())
    return deg, info


# ---------------------------------------------------------------------------
# Metrike
# ---------------------------------------------------------------------------

def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u


def metrike_po_strukturi(izvorna: np.ndarray, degradirana: np.ndarray) -> dict:
    """Dice i IoU za LV, MYO, LA zasebno + prosjek bez pozadine."""
    r = {}
    for s, oznaka in STRUKTURE.items():
        a, b = izvorna == oznaka, degradirana == oznaka
        r[f"dice_{s}"] = dice(a, b)
        r[f"iou_{s}"] = iou(a, b)
    r["dice_prosjek"] = float(np.mean([r[f"dice_{s}"] for s in STRUKTURE]))
    r["iou_prosjek"] = float(np.mean([r[f"iou_{s}"] for s in STRUKTURE]))
    return r
