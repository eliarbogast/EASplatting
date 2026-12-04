# Leave-one-scene-out on four scenes (preliminary; superseded by table N in `../../figures/README.md`)

## Earlier leave-one-scene-out on four scenes (preliminary, superseded by N: 40 / 35, 3 seeds)
**H. Evolve on three scenes, apply to the fourth. % kept on the unseen scene.** Kept as run; N reruns it at 41 / 36 on seven scenes.

*As is* = nothing searched on it. *Re-fit* = evolved weights kept, only the cutoff bisected on its fitness views (12 evaluations).
† = misses the floors on the unseen scene's fitness views.

| Unseen scene | its own sweep | its own CMA-ES / GA | as is: one cutoff / CMA-ES / GA | re-fit: CMA-ES / GA |
|---|---|---|---|---|
| bonsai | 52.0 | 39.6 / 43.1 | 57.1 / 51.3 / 54.6 | 43.5 / 46.9 |
| counter | 44.0 | 37.1 / 40.6 | 57.1 / 52.2 / 54.0 | 46.8 / 41.0 |
| garden | 57.1 | 50.9 / 52.9 | 55.6† / 51.8 / 54.6 | 50.9 / 53.9 |
| bicycle | 55.6 | 51.3 / 53.2 | 57.1 / 50.9† / 55.3† | 52.4 / 57.4 |

- **With the cutoff re-fit, borrowed weights beat the scene's own 1-D sweep in 6 of 8 cases** (not counter CMA-ES, not bicycle GA). 3 seeds, no significance tests; seeds spread widely on counter (CMA-ES 43.8-51.7).
- The gap to evolving on the scene itself ranges from 0.1 to 9.6 points.
- **As is,** evolved genomes keep fewer Gaussians than one transferred cutoff in every case, but miss the floors on bicycle. The shared cutoff is set by the hardest training scene, so it is often far from the unseen scene's best (counter: 52-57 % vs its own 44).
- "Unseen" means no search on it: its features still come from its own train views (`fisher` also uses its photos).
- Held-out test floors after the re-fit (CMA-ES / GA, of 3; counted with the older 0.02 dB tolerance): bonsai 0 / 1, counter 3 / 1, garden 0 / 0, bicycle 3 / 2.
