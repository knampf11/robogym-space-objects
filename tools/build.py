"""Erzeugt alle Objekte unter ``models/`` (Format wie kevinzakka/mujoco_scanned_objects).

Je Objekt ein Ordner mit

* ``model.xml``  – MJCF: Materialien, sichtbare Meshes (ohne Kollision), konvexe Kollisions-Meshes,
* ``model_visual_<k>.obj`` – sichtbare Meshes (je Farbe eines),
* ``model_collision_<k>.obj`` – konvexe Teile für die Kollision.

Quellen:

* NASA 3D Resources (https://github.com/nasa/NASA-3D-Resources), fester Commit :data:`NASA_COMMIT`:
  Satelliten, Asteroiden-Formmodelle, Saturn-V-Oberstufe, ISS-Schraubenschlüssel. Die Meshes
  werden vereinfacht, zentriert, skaliert und mit CoACD in konvexe Teile zerlegt.
* Prozedural (hier erzeugt, mit festem Zufallsstartwert): weitere Gesteinsbrocken und Weltraumschrott.

Aufruf (in der Build-Umgebung, siehe README)::

    python tools/build.py            # alle Objekte
    python tools/build.py rock_      # nur Objekte, deren Name so beginnt
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import coacd
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CACHE = ROOT / ".cache" / "nasa"
NASA_REPO = "nasa/NASA-3D-Resources"
NASA_COMMIT = "11ebb4ee043715aefbba6aeec8a61746fad67fa7"
NASA_URL = f"https://raw.githubusercontent.com/{NASA_REPO}/{NASA_COMMIT}/3D%20Printing/"

coacd.set_log_level("error")

# Farben (RGBA)
GOLD = (0.83, 0.66, 0.28, 1.0)
SILVER = (0.78, 0.79, 0.8, 1.0)
GREY = (0.55, 0.56, 0.58, 1.0)
DARK = (0.25, 0.26, 0.28, 1.0)
CELL = (0.1, 0.16, 0.42, 1.0)
WHITE = (0.9, 0.9, 0.88, 1.0)
ORANGE = (0.96, 0.5, 0.12, 1.0)
FIN = (0.98, 0.68, 0.3, 1.0)
ROCK = [(0.45, 0.42, 0.38, 1.0), (0.38, 0.36, 0.34, 1.0), (0.52, 0.47, 0.4, 1.0), (0.33, 0.32, 0.31, 1.0)]


@dataclass
class Part:
    mesh: trimesh.Trimesh
    color: tuple[float, float, float, float]
    convex: bool = False
    """True: das Teil ist selbst konvex und wird direkt als Kollisionsteil genutzt (ohne CoACD)."""


@dataclass
class Spec:
    name: str
    title: str
    size: float
    """Größte Kantenlänge [m] im Modell."""
    build: Callable[[], list[Part]]
    source: str
    max_faces: int = 20000
    hulls: int = 24
    threshold: float = 0.06
    tags: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ Helfer
def nasa(*files: str, offsets: list | None = None) -> trimesh.Trimesh:
    """STL(s) aus NASA 3D Resources (Ordner „3D Printing“), zwischengespeichert in .cache/."""
    meshes = []
    for k, f in enumerate(files):
        dest = CACHE / f
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(NASA_URL + urllib.parse.quote(f), headers={"User-Agent": "build"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        m = trimesh.load(dest, force="mesh")
        if offsets is not None:
            m.apply_translation(offsets[k])
        meshes.append(m)
    mesh = trimesh.util.concatenate(meshes)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def box(size, pos=(0, 0, 0), rot=None) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size)
    return _place(m, pos, rot)


def cyl(radius, height, pos=(0, 0, 0), rot=None, sections=24) -> trimesh.Trimesh:
    return _place(trimesh.creation.cylinder(radius=radius, height=height, sections=sections), pos, rot)


def hull(points) -> trimesh.Trimesh:
    return trimesh.convex.convex_hull(np.asarray(points, dtype=float))


def _place(m: trimesh.Trimesh, pos, rot) -> trimesh.Trimesh:
    if rot is not None:
        m.apply_transform(rot)
    m.apply_translation(pos)
    return m


def rot(axis, angle) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(angle, axis)


def between(p0, p1, radius, sections=12) -> trimesh.Trimesh:
    """Zylinder von p0 nach p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = trimesh.creation.cylinder(radius=radius, segment=[p0, p1], sections=sections)
    return m


# --------------------------------------------------------- prozedurale Objekte
def rock(seed: int, stretch=(1.0, 0.8, 0.65), bumps: int = 18, roughness: float = 0.22) -> list[Part]:
    """Unregelmäßiger Gesteinsbrocken: Ikosphäre mit zufälligen Beulen, Dellen und Kanten."""
    rng = np.random.default_rng(seed)
    m = trimesh.creation.icosphere(subdivisions=4)
    v = m.vertices.copy()
    r = np.ones(len(v))
    for _ in range(bumps):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        width = rng.uniform(0.3, 0.9)
        r += rng.uniform(-roughness, roughness) * np.exp(-((1 - v @ d) / width) ** 2 * 4)
    for _ in range(4):  # flache Bruchflächen
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        cut = rng.uniform(0.6, 0.85)
        proj = (v * r[:, None]) @ d
        r = np.where(proj > cut, r * cut / np.maximum(proj, 1e-9), r)
    r += rng.normal(scale=0.012, size=len(r))  # feine Körnung
    m.vertices = v * r[:, None] * np.asarray(stretch)
    trimesh.repair.fix_normals(m)
    return [Part(m, ROCK[seed % len(ROCK)])]


def solar_panel_fragment() -> list[Part]:
    """Abgerissenes Solarpaneel: Rahmenholm, Zellenstreifen mit gezackter Bruchkante."""
    rng = np.random.default_rng(7)
    parts = [Part(box((0.32, 0.018, 0.012), (0, -0.009, 0)), SILVER, True)]  # Holm
    n, w = 8, 0.04
    for k in range(n):
        length = rng.uniform(0.09, 0.2)
        x = -0.16 + w / 2 + k * w
        parts.append(Part(box((w - 0.003, length, 0.006), (x, length / 2, 0)), CELL, True))
    parts.append(Part(box((0.012, 0.012, 0.12), (0.12, -0.02, -0.06)), SILVER, True))  # Scharnierstummel
    return parts


def bent_plate() -> list[Part]:
    """Verbogene Aluminiumplatte aus drei gegeneinander geknickten Abschnitten."""
    parts, angle, x = [], 0.0, 0.0
    for k, (length, bend) in enumerate([(0.12, 0.0), (0.1, 0.45), (0.08, 0.8)]):
        angle += bend
        d = np.array([np.cos(angle), 0, np.sin(angle)])
        center = np.array([x, 0, 0]) + d * length / 2 if k == 0 else start + d * length / 2
        parts.append(Part(box((length, 0.14 - 0.02 * k, 0.004), center, rot((0, 1, 0), -angle)), GREY, True))
        start = center + d * length / 2
    return parts


def truss_segment() -> list[Part]:
    """Gitterstrebe: vier Längsholme mit Diagonalen, an einem Ende abgebrochen."""
    a, parts = 0.06, []
    lengths = [0.4, 0.36, 0.31, 0.38]
    corners = [(-a, -a), (a, -a), (a, a), (-a, a)]
    for (y, z), length in zip(corners, lengths):
        parts.append(Part(between((0, y, z), (length, y, z), 0.008), SILVER, True))
    for k in range(4):
        x0, x1 = k * 0.08, k * 0.08 + 0.08
        for i in range(4):
            (y0, z0), (y1, z1) = corners[i], corners[(i + 1) % 4]
            if x1 <= min(lengths[i], lengths[(i + 1) % 4]):
                parts.append(Part(between((x0, y0, z0), (x1, y1, z1), 0.004), GREY, True))
    return parts


def fuel_tank() -> list[Part]:
    """Treibstofftank (Kapsel) mit Montagering und Laschen."""
    tank = trimesh.creation.capsule(radius=0.09, height=0.16, count=[24, 12])
    parts = [Part(tank, WHITE, True), Part(cyl(0.097, 0.02), SILVER, True)]
    for k in range(4):
        a = k * np.pi / 2
        parts.append(Part(box((0.03, 0.012, 0.03), (0.11 * np.cos(a), 0.11 * np.sin(a), 0), rot((0, 0, 1), a)),
                          SILVER, True))
    parts.append(Part(cyl(0.012, 0.05, (0, 0, 0.19)), SILVER, True))  # Ventilstutzen
    return parts


def antenna_dish() -> list[Part]:
    """Abgebrochene Parabolantenne: Schale aus gekrümmten Kacheln (fehlender Sektor), Speisestütze."""
    parts, f, r_max = [], 0.12, 0.17
    rings, sectors = 3, 10
    z = lambda r: r * r / (4 * f)  # noqa: E731
    for i in range(rings):
        r0, r1 = r_max * i / rings, r_max * (i + 1) / rings
        for j in range(sectors):
            if j in (7, 8) and i > 0:  # herausgebrochenes Stück
                continue
            a0, a1 = 2 * np.pi * j / sectors, 2 * np.pi * (j + 1) / sectors
            pts = []
            for r in (r0, r1):
                for a in (a0, a1):
                    p = np.array([r * np.cos(a), r * np.sin(a), z(r)])
                    pts += [p, p + [0, 0, -0.006]]
            parts.append(Part(hull(pts), WHITE, True))
    parts.append(Part(between((0, 0, 0), (0.0, 0.0, f), 0.006), GREY, True))
    parts.append(Part(cyl(0.018, 0.03, (0, 0, f)), GREY, True))  # Speisehorn
    return parts


def bolt() -> list[Part]:
    """Sechskantschraube M12 x 50 mit Unterlegscheibe."""
    return [
        Part(cyl(0.0105, 0.008, (0, 0, 0.004), sections=6), SILVER, True),
        Part(cyl(0.012, 0.0025, (0, 0, -0.00125)), SILVER, True),
        Part(cyl(0.006, 0.05, (0, 0, -0.0275), sections=16), SILVER, True),
    ]


def nozzle() -> list[Part]:
    """Triebwerksdüse: Glocke aus 16 Segmenten, Hals und Flansch."""
    parts, n = [], 16
    profile = [(0.03, 0.0), (0.05, -0.08), (0.08, -0.16), (0.1, -0.22)]
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        for j in range(n):
            a0, a1 = 2 * np.pi * j / n, 2 * np.pi * (j + 1) / n
            pts = []
            for r, zz in ((r0, z0), (r1, z1)):
                for a in (a0, a1):
                    for t in (0.0, 0.005):
                        pts.append([(r + t) * np.cos(a), (r + t) * np.sin(a), zz])
            parts.append(Part(hull(pts), DARK, True))
    parts.append(Part(cyl(0.04, 0.03, (0, 0, 0.015)), GREY, True))
    parts.append(Part(cyl(0.06, 0.01, (0, 0, 0.035)), GREY, True))
    return parts


def pipe_flange() -> list[Part]:
    """Rohrstück mit Flansch (hohl, aus Segmenten)."""
    parts, n = [], 12
    for j in range(n):
        a0, a1 = 2 * np.pi * j / n, 2 * np.pi * (j + 1) / n
        pts = []
        for r in (0.03, 0.036):
            for a in (a0, a1):
                for zz in (0.0, 0.22):
                    pts.append([r * np.cos(a), r * np.sin(a), zz])
        parts.append(Part(hull(pts), SILVER, True))
        flange = []
        for r in (0.03, 0.065):
            for a in (a0, a1):
                for zz in (0.0, 0.012):
                    flange.append([r * np.cos(a), r * np.sin(a), zz])
        parts.append(Part(hull(flange), GREY, True))
    return parts


def fish() -> list[Part]:
    """Fisch: stromlinienförmiger Körper (zum Schwanz verjüngt), Gabelschwanz, Flossen, Augen."""
    body = trimesh.creation.icosphere(subdivisions=4)
    v = body.vertices * np.array([0.5, 0.13, 0.22])
    t = np.clip(-v[:, 0] / 0.5, 0.0, 1.0)  # 0 in der Mitte, 1 am Schwanzansatz
    v[:, 1:] *= (1 - 0.6 * t ** 1.5)[:, None]
    v[:, 2] += 0.03 * (v[:, 0] / 0.5) ** 2  # leicht gewölbter Rücken
    body.vertices = v
    trimesh.repair.fix_normals(body)

    def fin(*outline, half=0.008):
        """Flache Flosse aus einem Umriss: (x, z) in der Mittelebene oder (x, y, z) waagerecht; Dicke 2*half."""
        normal = np.array([0.0, 1.0, 0.0]) if len(outline[0]) == 2 else np.array([0.0, 0.0, 1.0])
        pts = []
        for p in outline:
            p = np.array([p[0], 0.0, p[1]]) if len(p) == 2 else np.asarray(p, float)
            pts += [p + normal * half, p - normal * half]
        return hull(pts)

    parts = [
        Part(body, ORANGE),
        # Schwanzflosse (Gabel aus zwei Lappen), Rückenflosse, Afterflosse
        Part(fin((-0.44, 0.01), (-0.47, 0.05), (-0.8, 0.3), (-0.7, 0.03)), FIN, True),
        Part(fin((-0.44, -0.01), (-0.47, -0.05), (-0.8, -0.26), (-0.7, -0.03)), FIN, True),
        Part(fin((0.16, 0.17), (-0.02, 0.37), (-0.12, 0.34), (-0.26, 0.12)), FIN, True),
        Part(fin((-0.14, -0.12), (-0.28, -0.26), (-0.36, -0.22), (-0.36, -0.07)), FIN, True),
    ]
    for s in (1, -1):  # Brustflossen und Augen links/rechts
        parts.append(Part(fin((0.22, 0.08 * s, -0.05), (0.04, 0.2 * s, -0.13), (0.1, 0.21 * s, -0.09),
                              (0.18, 0.08 * s, -0.02)), FIN, True))
        eye = trimesh.creation.icosphere(subdivisions=2, radius=0.042)
        parts.append(Part(_place(eye, (0.33, 0.082 * s, 0.06), None), WHITE, True))
        pupil = trimesh.creation.icosphere(subdivisions=2, radius=0.022)
        parts.append(Part(_place(pupil, (0.345, 0.112 * s, 0.062), None), DARK, True))
    return parts


# --------------------------------------------------------------- Objektliste
def _nasa_part(color, *files, offsets=None, convex=False) -> Callable[[], list[Part]]:
    return lambda: [Part(nasa(*files, offsets=offsets), color, convex)]


_NASA = f"NASA 3D Resources ({NASA_REPO}, Commit {NASA_COMMIT[:7]})"
_OWN = "prozedural erzeugt (tools/build.py)"
_A = "Asteroid {0}/Asteroid {0}.stl".format

OBJECTS: list[Spec] = [
    # Satelliten
    Spec("satellite_landsat9", "Satellit Landsat 9", 0.8, _nasa_part(SILVER, "Landsat 9/Landsat 9.stl"),
         _NASA, threshold=0.03, hulls=-1),
    Spec("satellite_galileo", "Raumsonde Galileo", 0.6, _nasa_part(GOLD, "Galileo/Galileo.stl"), _NASA,
         threshold=0.03, hulls=-1),
    Spec("satellite_cygnss", "Kleinsatellit CYGNSS", 0.5, _nasa_part(SILVER, "Cyclone Global Navigation Satellite "
         "System (CYGNSS)/Cyclone Global Navigation Satellite System (CYGNSS).stl"), _NASA, threshold=0.04),
    Spec("satellite_cubesat_1u", "CubeSat 1U", 0.1135, _nasa_part(
        SILVER, "CubeSat/CubeSat bottom.stl", "CubeSat/CubeSat middle.stl", "CubeSat/CubeSat top.stl",
        offsets=[(0, 0, 0), (-0.5, -0.6, 8.8), (0, 0, 105.2)]), _NASA, threshold=0.03, hulls=30),
    Spec("satellite_dart", "Raumsonde DART", 0.6, _nasa_part(GREY, "Double Asteroid Redirection Test (DART)/"
         "Double Asteroid Redirection Test (DART).stl"), _NASA, threshold=0.03, hulls=-1),
    # Gesteinsbrocken: Asteroiden-Formmodelle (NASA), verkleinert
    Spec("rock_bennu", "Gesteinsbrocken Bennu (Asteroid)", 0.25, _nasa_part(ROCK[1], _A("101955 Bennu")), _NASA),
    Spec("rock_geographos", "Gesteinsbrocken Geographos (Asteroid)", 0.35,
         _nasa_part(ROCK[0], _A("1620 Geographos")), _NASA),
    Spec("rock_kleopatra", "Gesteinsbrocken Kleopatra (Asteroid)", 0.3, _nasa_part(ROCK[2], _A("216 Kleopatra")),
         _NASA),
    Spec("rock_itokawa", "Gesteinsbrocken Itokawa (Asteroid)", 0.3, _nasa_part(ROCK[0], _A("25143 Itokawa")), _NASA),
    Spec("rock_toutatis", "Gesteinsbrocken Toutatis (Asteroid)", 0.4, _nasa_part(ROCK[3], _A("4179 Toutatis")), _NASA),
    Spec("rock_eros", "Gesteinsbrocken Eros (Asteroid)", 0.4, _nasa_part(ROCK[2], _A("433 Eros")), _NASA),
    Spec("rock_mithra", "Gesteinsbrocken Mithra (Asteroid)", 0.2, _nasa_part(ROCK[1], _A("4486 Mithra")), _NASA),
    Spec("rock_golevka", "Gesteinsbrocken Golevka (Asteroid)", 0.15, _nasa_part(ROCK[3], _A("6489 Golevka")), _NASA),
    Spec("rock_1996hw1", "Gesteinsbrocken 1996 HW1 (Asteroid)", 0.2, _nasa_part(ROCK[0], _A("8567 1996 HW1")), _NASA),
    # Gesteinsbrocken: prozedural
    Spec("rock_fragment_small", "Gesteinssplitter klein", 0.06, lambda: rock(11, (1.0, 0.7, 0.5)), _OWN, hulls=12),
    Spec("rock_fragment_medium", "Gesteinsbrocken mittel", 0.12, lambda: rock(23, (1.0, 0.85, 0.7)), _OWN, hulls=16),
    Spec("rock_boulder", "Gesteinsbrocken groß", 0.3, lambda: rock(42, (1.0, 0.9, 0.75), bumps=24), _OWN),
    # Weltraumschrott
    Spec("debris_saturn_v_s_ivb", "Weltraumschrott: Raketenoberstufe S-IVB (Saturn V)", 0.7,
         _nasa_part(WHITE, "Saturn V Rocket/S-IV b.stl"), _NASA, threshold=0.03, hulls=-1),
    Spec("debris_iss_wrench", "Weltraumschrott: Schraubenschlüssel von der ISS", 0.2,
         _nasa_part(GREY, "International Space Station Tools/wrench.stl"), _NASA, hulls=12),
    Spec("debris_solar_panel_fragment", "Weltraumschrott: Solarpaneel-Bruchstück", 0.32, solar_panel_fragment, _OWN),
    Spec("debris_bent_plate", "Weltraumschrott: Verbogene Trümmerplatte", 0.28, bent_plate, _OWN),
    Spec("debris_truss_segment", "Weltraumschrott: Gitterstrebe (Bruchstück)", 0.4, truss_segment, _OWN),
    Spec("debris_fuel_tank", "Weltraumschrott: Treibstofftank", 0.34, fuel_tank, _OWN),
    Spec("debris_antenna_dish", "Weltraumschrott: Abgebrochene Antennenschüssel", 0.34, antenna_dish, _OWN),
    Spec("debris_bolt", "Weltraumschrott: Sechskantschraube M12", 0.06, bolt, _OWN),
    Spec("debris_nozzle", "Weltraumschrott: Triebwerksdüse", 0.24, nozzle, _OWN),
    Spec("debris_pipe_flange", "Weltraumschrott: Rohrstück mit Flansch", 0.22, pipe_flange, _OWN),
    # Sonstiges
    Spec("fish", "Fisch", 0.3, fish, _OWN, threshold=0.03),
]


# ----------------------------------------------------------------- Ausgabe
def _write_obj(mesh: trimesh.Trimesh, path: Path) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _simplify(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    out = mesh.simplify_quadric_decimation(face_count=max_faces)
    trimesh.repair.fix_normals(out)
    return out


def _decompose(mesh: trimesh.Trimesh, spec: Spec) -> list[trimesh.Trimesh]:
    src = _simplify(mesh, 3000)
    # Suchtiefe klein halten: mit den Standardwerten dauert ein Objekt mehrere Minuten
    parts = coacd.run_coacd(coacd.Mesh(src.vertices, src.faces), threshold=spec.threshold,
                            max_convex_hull=spec.hulls, preprocess_resolution=40, mcts_iterations=40,
                            mcts_max_depth=2, mcts_nodes=10, seed=1)
    return [trimesh.Trimesh(v, f).convex_hull for v, f in parts]


def build(spec: Spec) -> dict:
    parts = spec.build()
    # gemeinsam zentrieren und auf die größte Kantenlänge skalieren
    allm = trimesh.util.concatenate([p.mesh for p in parts])
    lo, hi = allm.bounds
    scale = spec.size / float(np.max(hi - lo))
    center = (lo + hi) / 2
    for p in parts:
        p.mesh = p.mesh.copy()
        p.mesh.apply_translation(-center)
        p.mesh.apply_scale(scale)

    out = MODELS / spec.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # sichtbar: ein Mesh je Farbe
    colors: dict[tuple, list[trimesh.Trimesh]] = {}
    for p in parts:
        colors.setdefault(p.color, []).append(p.mesh)
    visual = []
    budget = max(2000, spec.max_faces // max(len(colors), 1))
    for k, (color, meshes) in enumerate(colors.items()):
        mesh = _simplify(trimesh.util.concatenate(meshes), budget)
        _write_obj(mesh, out / f"model_visual_{k}.obj")
        visual.append((f"model_visual_{k}", f"material_{k}", color))

    # Kollision: konvexe Teile direkt, alles andere mit CoACD zerlegt
    hulls = [p.mesh.convex_hull for p in parts if p.convex]
    rest = [p.mesh for p in parts if not p.convex]
    if rest:
        hulls += _decompose(trimesh.util.concatenate(rest), spec)
    for k, h in enumerate(hulls):
        _write_obj(h, out / f"model_collision_{k}.obj")

    xml = ['<mujoco model="model">', "  <asset>"]
    for mesh, mat, color in visual:
        rgba = " ".join(f"{c:g}" for c in color)
        xml.append(f'    <material name="{mat}" rgba="{rgba}" specular="0.3" shininess="0.3"/>')
        xml.append(f'    <mesh name="{mesh}" file="{mesh}.obj"/>')
    for k in range(len(hulls)):
        xml.append(f'    <mesh name="model_collision_{k}" file="model_collision_{k}.obj"/>')
    xml += ["  </asset>", "  <worldbody>", '    <body name="model">']
    for mesh, mat, _color in visual:
        xml.append(f'      <geom material="{mat}" mesh="{mesh}" type="mesh" contype="0" conaffinity="0" group="2"/>')
    for k in range(len(hulls)):
        xml.append(f'      <geom mesh="model_collision_{k}" type="mesh" group="3"/>')
    xml += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    (out / "model.xml").write_text("\n".join(xml), encoding="utf-8")

    size = sum(f.stat().st_size for f in out.iterdir())
    ext = np.round((hi - lo) * scale * 1000).astype(int).tolist()
    print(f"{spec.name:30s} {len(hulls):3d} Kollisionsteile  {ext} mm  {size / 1e6:5.2f} MB")
    return {"name": spec.name, "title": spec.title, "size_mm": ext, "source": spec.source}


def main(prefix: str = "") -> None:
    chosen = [s for s in OBJECTS if s.name.startswith(prefix)]
    info = [build(s) for s in chosen]
    if not prefix:  # Übersicht für README/Index
        (ROOT / "objects.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
