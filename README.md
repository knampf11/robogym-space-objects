# RoboGym Space Objects

Weltraumobjekte für die MuJoCo-Simulation [RoboGym / orbital-robotics-gym](https://github.com/maiereric/orbital-robotics-gym):
Satelliten, Gesteinsbrocken und Weltraumschrott, die im Teach Pendant über
**Objekt → Katalog …** gesucht und live als schwereloses Objekt eingesetzt werden können.

Das Format entspricht [kevinzakka/mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects):
je Objekt ein Ordner unter `models/` mit

```
model.xml                 MJCF: Materialien, sichtbare Meshes, Kollisions-Meshes
model_visual_<k>.obj      sichtbare Meshes (je Farbe eines, ohne Kollision)
model_collision_<k>.obj   konvexe Teile für die Kollision
```

Die Größen sind für die Simulation gewählt (größte Kantenlänge in `objects.json`, z. B. Landsat 9
0,8 m statt real rund 3 m), damit der Roboter die Objekte greifen kann. Beim Einsetzen lässt sich
im Katalog eine andere Größe angeben.

## Objekte

| Ordner | Name | Quelle |
|---|---|---|
| `satellite_landsat9` | Satellit Landsat 9 | NASA |
| `satellite_galileo` | Raumsonde Galileo | NASA |
| `satellite_cygnss` | Kleinsatellit CYGNSS | NASA |
| `satellite_cubesat_1u` | CubeSat 1U (113,5 mm, Originalgröße) | NASA |
| `satellite_dart` | Raumsonde DART | NASA |
| `rock_bennu`, `rock_geographos`, `rock_kleopatra`, `rock_itokawa`, `rock_toutatis`, `rock_eros`, `rock_mithra`, `rock_golevka`, `rock_1996hw1` | Gesteinsbrocken nach echten Asteroiden-Formmodellen | NASA |
| `rock_fragment_small`, `rock_fragment_medium`, `rock_boulder` | Gesteinssplitter und -brocken | prozedural |
| `debris_saturn_v_s_ivb` | Raketenoberstufe S-IVB (Saturn V) | NASA |
| `debris_iss_wrench` | Schraubenschlüssel von der ISS | NASA |
| `debris_solar_panel_fragment` | Solarpaneel-Bruchstück | prozedural |
| `debris_bent_plate` | Verbogene Trümmerplatte | prozedural |
| `debris_truss_segment` | Gitterstrebe (Bruchstück) | prozedural |
| `debris_fuel_tank` | Treibstofftank | prozedural |
| `debris_antenna_dish` | Abgebrochene Antennenschüssel | prozedural |
| `debris_bolt` | Sechskantschraube M12 | prozedural |
| `debris_nozzle` | Triebwerksdüse | prozedural |
| `debris_pipe_flange` | Rohrstück mit Flansch | prozedural |
| `fish` | Fisch | prozedural |

`objects.json` enthält je Objekt Anzeigename, Maße und Quelle; RoboGym liest daraus die Namen
für die Suche.

## Herkunft und Lizenz

* **NASA-Objekte:** abgeleitet aus [NASA 3D Resources](https://github.com/nasa/NASA-3D-Resources)
  (Commit `11ebb4e`, Ordner „3D Printing“): vereinfacht, zentriert, skaliert und mit
  [CoACD](https://github.com/SarahWeiii/CoACD) in konvexe Kollisionsteile zerlegt. Die NASA stellt
  diese Modelle frei zur Verfügung; es gelten die
  [NASA Images and Media Usage Guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).
  Die Nutzung bedeutet keine Billigung durch die NASA.
* **Prozedurale Objekte, Build-Skript und MJCF-Dateien:** MIT-Lizenz (siehe `LICENSE`).

## Neu erzeugen

Alle Dateien unter `models/` entstehen mit `tools/build.py` (feste Zufallsstartwerte, NASA-Quellen
auf festem Commit):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-build.txt     # Windows; Linux/macOS: .venv/bin/python
.venv/Scripts/python tools/build.py                                # alle Objekte (ca. 10 min)
.venv/Scripts/python tools/build.py rock_                          # nur Objekte, deren Name so beginnt
```

Ein neues Objekt kommt als Eintrag in `OBJECTS` in `tools/build.py` dazu. Nach dem Push muss in
RoboGym der Index auf den neuen Commit gesetzt werden (in `src/`):

```bash
python -m simulation.catalog --update-index --index ../assets/catalog/space_objects.json --commit <sha>
```
