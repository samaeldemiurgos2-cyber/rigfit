# Benchmarks

`partfit` on eleven public scenes of AI-generated concept views and Tripo H3.5 PBR parts: characters, creatures, a mech, a vehicle, a spacecraft and furniture, 3 to 6 parts each, all with the same settings.

## Visual Comparisons

### Humanoid Ranger

![Ranger comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_ranger.jpg)

### Quadruped Warhorse

![Warhorse comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_warhorse.jpg)

### Mech Walker

![Mech comparison across Concept, PartFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_mech.jpg)

## Match to the Views

How well every part covers the pixels that the concept views give it: intersection over union, over all four views together, as a mean over the parts; 1 is perfect. Each result is seen through cameras fitted to it. The pixels of the parts are our best masks (SAM 3.1), the same for every method.

| Method | Ranger ↑ | Warhorse ↑ | Mech ↑ | Notes |
|---|---:|---:|---:|---|
| **PartFit (Ours)** | **0.85** | **0.79** | **0.78** | Mean of three runs |
| Raw Placement | 0.20 | 0.12 | 0.16 | Initial placement with severe clipping and mis-scaling |
| Blender SW + DT | 0.32 | 0.22 | 0.11 | Shrinkwrap crushes armor plates and cloth straight into the base mesh |
| RSWT + ARAP | 0.27 | 0.09 | 0.16 | Severe clipping and 106%–210% surface strain |

### All Scenes, v0.2 to v0.3

| Scene | v0.2 ↑ | v0.3 ↑ | v0.2 seconds ↓ | v0.3 seconds ↓ |
|---|---:|---:|---:|---:|
| Ranger | 0.72 | 0.85 | 210 | 59 |
| Warhorse | 0.41 | 0.79 | 100 | 38 |
| Mech | 0.53 | 0.78 | 117 | 47 |
| Chibi Mage | 0.73 | 0.88 | 156 | 56 |
| Winged Dragon | 0.44 | 0.68 | – | 47 |
| Fox Samurai | 0.44 | 0.75 | – | 58 |
| Armored Bear | 0.63 | 0.76 | – | 67 |
| Cyber Hound | 0.59 | 0.71 | – | 42 |
| Starfighter | 0.66 | 0.76 | – | 47 |
| Off-Road Truck | 0.38 | 0.56 | 135 | 50 |
| Royal Throne | 0.61 | 0.70 | – | 53 |
| **Mean** | **0.56** | **0.75** | **143** | **50** (of the same five) |

Seconds are for one scene on an RTX 3090, from its files to the exported model, without the calls to Gemini and SAM. Both versions ran alone on the same machine; v0.2 was timed on five of the scenes. The scenes' bases already fit the views, so all runs use `--warp none`.

The numbers on this page were measured with `nvdiffrast`, before our own rasterizer took its place. Side by side on one machine with RTX 3090s, three runs each, the new one matches the views better (0.74 → 0.77, mean of the eleven scenes) and takes longer (47 → 58 seconds, mean of the same five).

### Any Orientation, Any Framing

The same eleven scenes with the input changed, the right answer being the same:

| Input | v0.3 ↑ |
|---|---:|
| As given | 0.75 |
| Every part turned by a random rotation | 0.74 |
| Every picture shrunk to 70 % and moved, each view elsewhere | 0.73 |

## Mesh Overlaps

Exact bidirectional edge-triangle intersections against the full base mesh and between all pairs of parts.

| Method | Ranger ↓ | Warhorse ↓ | Mech ↓ |
|---|---:|---:|---:|
| PartFit (Ours) | 62,592 | 13,354 | 16,735 |
| PartFit (Ours), `--contact` | 42,712 | 6,289 | 14,748 |
| Raw Placement | 41,219 | 20,581 | 28,262 |
| Blender SW + DT | 172,251 | 100,231 | 80,256 |
| RSWT + ARAP | 199,525 | 31,807 | 76,865 |

Parts overlap most where clothes lie on one another, as on the Ranger, and more than in v0.2 (9,985 | 10,417 | 9,080). PartFit puts what the views show first: its parts lie as close to the body and to one another as drawn, and close layers cut into each other. Most of it is out of sight, since the layers are put in the order the views show. `--contact` trades some of the match for fewer overlaps: 0.84 | 0.78 | 0.78 on the same three scenes.

## Dependencies

| | v0.2 | v0.3 |
|---|---:|---:|
| Packages in `partfit[gpu]` | 10 | 4 (`torch`, `warp-lang`, `timm`, `transformers`) |
| Lines of Python in `src/` | 12,988 | 4,709 |

v0.2 also needs `nvdiffrast`, installed separately and for non-commercial use only. v0.3 does not.

## Notes

- **No species templates or rig heuristics.** The same pipeline runs on humanoids, quadrupeds, stylized characters, vehicles, and mechs without species presets, bone-name mapping, or manual per-part rules.
- **Still hard.** Thin or small parts that the views barely show, such as the truck's side steps and the dragon's helm, match worst. A part that is nearly round about an axis, such as a belt or a hat, can come out turned about it in some runs, with its buckle off to the side; the match hardly shows that.
- **Failed physics baselines excluded from the visual plates.** Standard cloth/IPC simulators (`Blender Cloth Collision` timed out at >58 min / 16–19 GiB RAM; `pyuipc` GPU IPC rejected all 3 initial states due to 21k–41k starting penetrations) could not process raw AI-generated overlapping assemblies at all.
