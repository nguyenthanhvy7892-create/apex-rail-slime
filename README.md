# Apex Rail Optimizer (`entry.py`) — Beat the Slime Mould

A deterministic, city-agnostic railway network optimizer written from scratch for [Beat the Slime Mould](https://github.com/LordSecretive/beat-the-slime-mould).

## Practice Score: **59.1** (5/5 cities beaten)

| City | Score | Track (Yours / Real) | People Near (Yours / Real) | Mean Detour (Yours / Real) | Cut-Off Share (Yours / Real) |
|---|---:|---:|---:|---:|---:|
| Berlin | **40.5** | 373.1 km (922.2 km) | 0.7337 (0.6420) | 1.3539 (1.4985) | 0.0050 (0.0352) |
| Madrid | **57.8** | 410.6 km (710.4 km) | 0.7601 (0.7340) | 1.3671 (1.4535) | 0.0000 (0.1281) |
| Seoul | **52.8** | 580.9 km (1100.8 km) | 0.7601 (0.7245) | 1.3693 (1.4220) | 0.0000 (0.0479) |
| Vienna | **59.7** | 363.4 km (608.6 km) | 0.7075 (0.6799) | 1.3681 (1.5957) | 0.0422 (0.2713) |
| Warsaw | **84.5** | 355.8 km (421.1 km) | 0.5599 (0.5092) | 1.3473 (1.5856) | 0.0797 (0.3853) |

## Method (100% City-Agnostic & Deterministic)

1. **2-Edge-Connected Backbone:** Constructs a deterministic multi-start Nearest-Neighbor + 2-Opt + Or-Opt TSP tour over all population peaks (`0.000` cut-off share out of the box), adds population-aware shortest detour chords until both all-peak and dense-core mean detours beat universal bounds, prunes redundant links, and contracts acute junctions into Fermat/Steiner points.
2. **Population-Aware Backbone Bending:** Gently bows long 2-core links toward adjacent high-density cells (gated by detour and marginal people-per-km efficiency) so backbone links do heavy coverage duty before standalone spurs are grown.
3. **Submodular Short-Stopped Coverage Spurs:** Greedily attaches exact `0.995 km`-radius coverage spurs with analytic short-stopping and 2D disk-intersection tip pullback until meeting the universal UN/OECD urban-centre density coverage threshold (`pop >= 1,500/km^2` + safety buffer), followed by spur-fork Steiner Y-merging, connected-component-safe reverse-delete pruning, and continuous non-peak node tightening.

## Usage

```bash
pip install -r requirements.txt
python entry.py city.json network.json
```

Dependencies: standard library + `numpy`, `scipy`, `networkx` (zero internet access, zero hardcoded city data, byte-identical deterministic output across runs).
