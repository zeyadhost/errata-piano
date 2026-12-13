# Errata listening pack

Frozen ASAP test excerpts. Every render uses the Salamander Grand Piano SF2, FluidSynth `-ni -g 0.65 -R 1 -C 0 -r 48000`, 192 kbps MP3, -16.0 LUFS integrated loudness, -1.0 dBFS true-peak ceiling, cfg 1.60, sigma0 1.00, and 12 Euler ODE steps. Seeds are the stochastic decode base seeds 42 and 7; per-window child streams add the window start. These are performance renders, not preference claims.

The slow lyrical excerpt is Rachmaninoff Prelude op.23 no.4, selected from the frozen test split because the existing 14M per-piece evaluation places it among the model's weakest slow lyrical pieces.

| file | command | honest note |
| --- | --- | --- |
| `chopin-etude-op25-10-errata-1.3m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece chopin-etude-op25-10 --model errata-1.3m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 14.8s; velocity mean 66.5, spread 11.3, range 17–96; 177 pedal events. |
| `chopin-etude-op25-10-errata-1.3m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece chopin-etude-op25-10 --model errata-1.3m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 15.5s; velocity mean 75.6, spread 13.3, range 8–103; 177 pedal events. |
| `chopin-etude-op25-10-errata-14m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece chopin-etude-op25-10 --model errata-14m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 16.9s; velocity mean 66.5, spread 10.2, range 26–91; 150 pedal events. |
| `chopin-etude-op25-10-errata-14m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece chopin-etude-op25-10 --model errata-14m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 16.5s; velocity mean 74.6, spread 12.5, range 13–100; 167 pedal events. |
| `bach-fugue-bwv862-errata-1.3m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece bach-fugue-bwv862 --model errata-1.3m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 25.0s; velocity mean 55.2, spread 10.8, range 27–86; 200 pedal events. |
| `bach-fugue-bwv862-errata-1.3m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece bach-fugue-bwv862 --model errata-1.3m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 25.4s; velocity mean 62.1, spread 12.9, range 14–94; 199 pedal events. |
| `bach-fugue-bwv862-errata-14m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece bach-fugue-bwv862 --model errata-14m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 26.6s; velocity mean 54.8, spread 10.6, range 26–81; 172 pedal events. |
| `bach-fugue-bwv862-errata-14m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece bach-fugue-bwv862 --model errata-14m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 28.7s; velocity mean 61.2, spread 11.1, range 15–92; 170 pedal events. |
| `rachmaninoff-prelude-op23-4-errata-1.3m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece rachmaninoff-prelude-op23-4 --model errata-1.3m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 23.0s; velocity mean 55.7, spread 10.3, range 24–84; 187 pedal events. |
| `rachmaninoff-prelude-op23-4-errata-1.3m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece rachmaninoff-prelude-op23-4 --model errata-1.3m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 26.0s; velocity mean 62.0, spread 15.3, range 10–102; 193 pedal events. |
| `rachmaninoff-prelude-op23-4-errata-14m-seed42.mp3` | `python scripts/41_render_listening_pack.py --piece rachmaninoff-prelude-op23-4 --model errata-14m --seed 42 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 23.2s; velocity mean 57.7, spread 9.5, range 28–90; 170 pedal events. |
| `rachmaninoff-prelude-op23-4-errata-14m-seed7.mp3` | `python scripts/41_render_listening_pack.py --piece rachmaninoff-prelude-op23-4 --model errata-14m --seed 7 --cfg 1.60 --sigma0 1.00 --steps 12` | 256 notes over 25.4s; velocity mean 65.4, spread 15.5, range 11–107; 171 pedal events. |

## Model-pair observations

Objective differences only; neither line is a preference claim.
- Chopin Etude op.25 no.10, seed 42: Errata-14M is 2.1s slower, mean velocity 0.0 lower, velocity spread 1.1 narrower, and uses 27 fewer pedal events than Errata-1.3M.
- Chopin Etude op.25 no.10, seed 7: Errata-14M is 1.1s slower, mean velocity 1.0 lower, velocity spread 0.7 narrower, and uses 10 fewer pedal events than Errata-1.3M.
- Bach Fugue BWV 862, seed 42: Errata-14M is 1.6s slower, mean velocity 0.4 lower, velocity spread 0.2 narrower, and uses 28 fewer pedal events than Errata-1.3M.
- Bach Fugue BWV 862, seed 7: Errata-14M is 3.3s slower, mean velocity 0.9 lower, velocity spread 1.8 narrower, and uses 29 fewer pedal events than Errata-1.3M.
- Rachmaninoff Prelude op.23 no.4, seed 42: Errata-14M is 0.2s slower, mean velocity 2.0 higher, velocity spread 0.8 narrower, and uses 17 fewer pedal events than Errata-1.3M.
- Rachmaninoff Prelude op.23 no.4, seed 7: Errata-14M is 0.5s faster, mean velocity 3.4 higher, velocity spread 0.2 wider, and uses 22 fewer pedal events than Errata-1.3M.

## Seed-pair observations
- Chopin Etude op.25 no.10, Errata-1.3M: seed 7 is 0.7s slower and mean velocity 9.1 higher than seed 42.
- Chopin Etude op.25 no.10, Errata-14M: seed 7 is 0.4s faster and mean velocity 8.1 higher than seed 42.
- Bach Fugue BWV 862, Errata-1.3M: seed 7 is 0.4s slower and mean velocity 6.9 higher than seed 42.
- Bach Fugue BWV 862, Errata-14M: seed 7 is 2.1s slower and mean velocity 6.4 higher than seed 42.
- Rachmaninoff Prelude op.23 no.4, Errata-1.3M: seed 7 is 3.0s slower and mean velocity 6.3 higher than seed 42.
- Rachmaninoff Prelude op.23 no.4, Errata-14M: seed 7 is 2.2s slower and mean velocity 7.8 higher than seed 42.

## Excerpt windows

| piece | frozen-test performance | notes | quadrant |
| --- | --- | --- | --- |
| Chopin Etude op.25 no.10 | `Chopin/Etudes_op_25/10/Ahn02.mid` | 1518–1774 exclusive, 256 notes | 1 |
| Bach Fugue BWV 862 | `Bach/Fugue/bwv_862/Song04M.mid` | 303–559 exclusive, 256 notes | 2 |
| Rachmaninoff Prelude op.23 no.4 | `Rachmaninoff/Preludes_op_23/4/ChenGuang12M.mid` | 517–773 exclusive, 256 notes | 2 |

## Decode settings

cfg 1.60; sigma0 1.00; 12 explicit Euler steps; window length 128; stride 96; emotion quadrant fixed per excerpt as listed above. The same fixed settings were used for both models and both seeds.
