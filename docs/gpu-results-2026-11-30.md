# Round 5 on-pod experiment results (filled in by the orchestrator)

## E0 — view alignment (run 2026-11-30 on the real figure results, CPU, 60k-face copies)
Hunyuan3D-2.1 entry 20261130-112011-23c (whole photo incl. light stand), tolerant IoU vs cutout:

    not mirrored  az:   0     45     90    135    180    225    270    315
        el  0      0.884  0.627  0.431  0.381  0.428  0.504  0.566  0.598
        el 10      0.895  0.633  0.417  0.366  0.429  0.506  0.579  0.591
        el 20      0.825  0.573  0.413  0.350  0.435  0.507  0.531  0.562
    mirrored: same table shifted by 180 (best 0.890 at az 180, el 10)

Best: az=0, el=10, not mirrored, IoU 0.895 → clear maximum; output IS aligned to the photo's view. Thumbnails/sheets rendered at az 0 show the figure's front.
=> VIEW_PRIOR for hunyuan21 = az 0 as specified (elevation ~10 for this photo).

Same cutout, best-only scores:
- Hunyuan3D-2.1: sil=89.5 missing=0.038 extra=0.060 thin_keep=0.91 (az 0, el 10)
- TripoSG (20261130-112227-d4a): sil=50.6 missing=0.395 extra=0.192 thin_keep=0.38 (az 15, el 20) — it dropped the light stand and base; the score agrees with the human ranking (Hunyuan clearly better).

## E1–E6, R1 — not run yet (need the GPU while the user is not generating)

## E1 — decoders (run 2026-11-30, RTX 3090 community pod, 31 GB RAM limit, figure photo, seed 42, 50 steps)
Upstream HierarchicalVolumeDecoding is broken at the pinned commits (integer dtype for coordinates → empty torch.cat).
Replaced by hy21.HierDecoder (commit 86f2a90). Sampling 32.2 s (7.6 GB peak).

| decode | secs | VRAM peak | faces | note |
|---|---|---|---|---|
| dense512 | 103.2 | 8.64 GB | 897,782 | upstream default |
| hier512 (ours, fp16) | 5.1 | 8.45 GB | 897,782 | identical to dense512: 0.000 mm p95 |
| hierf512 (fp32) | 14.5 | 8.49 GB | 897,698 | 0.017 mm p95 vs dense512 |
| flash256 | 1.1 | 7.33 GB | 216,018 | 1.2 mm p95 vs hier512 |
| hier768 (fp32) | 42.0 | 12.22 GB | 2,024,498 | vs hier512: p50 0.015, p95 0.054, max 0.16 mm at 150 mm |
| hierh768 (fp16) | 16.7 | 12.18 GB | 2,025,472 | 0.013 mm p95 vs fp32 |

Decisions: FINE_DECODER = "hier"; 32-bit path off; 768 works but gives no visible gain on face/fur (close-ups identical) —
decode resolution is not the bottleneck, the latent is. thin_p5 unchanged (0.85 → 0.86 mm).

## E4 — 30 vs 50 steps (seed 42): different shape (p95 3.8 mm, max 14 mm apart; 19.4 s vs 32 s). Keep 50 for candidates.
## E5 — guidance 7.5 vs 5.0: different shape (p95 2.0 mm); score 90.5 vs 90.6. Keep guidance_alt = null.
## E3 — framing: square435 pre-framing: sil 91.8 vs 90.6, 874k faces. Keep prep.preframe = true.
drop_thin strength 2 on this photo removed only the boom (area 8 %, bbox gain 14 %), left the pole and the lamp
(lamp ends up fused next to the head). The figure got visibly more detail (hat badges, hair strands, tie, lacing;
1.24 M faces, thin_p5 1.29 mm) because it fills more of the input. Keep thin removal off by default; subject size in the
frame is the strongest lever seen so far.
## E2 — seeds 42–47, hier512, scored against the cutout
s42 90.6, s43 92.6, s44 94.6, s45 97.1, s46 89.9, s47 91.1 (spread 7.2). By eye s45 is better than s42 (face has
nose/mouth, lamp barn doors correct) → the score agrees with the eye on this photo. tie 1.5 and per_round 4 stand.
## E6 — not run. R1 (UltraShape) — blocked by the session's safety classifier; waiting for the user.

## Real auto-optimise run (2026-11-30, RTX 3090, standard mode, figure photo, app code at 86f2a90)
8 candidates (2 rounds), picked seed 44 (93.4; runner-up 91.4), stop = no gain in round 2, fine 399,978 faces,
finer 799,930 faces (0.06 mm p95 from fine → was judged "better"; now same_mm = 0.10 and finer is thorough-only,
commit 436e882). 8 min 51 s against an estimate of 9 min. Candidate ≈ 43 s each, fine rung 45 s, finer 100 s.
Every draft candidate got "不封閉（−3）" (drafts are not watertight before repair) — a constant offset, harmless.

## R1 — UltraShape 1.0 trial: PASSED on quality (run 2026-11-30 on the same pod; the user approved the trial)
Setup in venv B (python 3.12, torch 2.6.0+cu126): cubvh @ de1badf built in 3 min 11 s with FORCE_CUDA=1
--no-build-isolation; `pip install omegaconf einops timm scikit-image trimesh pymeshlab` and
`pip install --no-deps pytorch-lightning==1.9.5 torchmetrics lightning-utilities` worked. Stubs for `flash_attn`
(not installed) and `rembg` on PYTHONPATH were enough. Checkpoint `ultrashape_v1.pt` 7,366,231,254 bytes; torch.load
worked without touching weights_only.
!! The unconstrained pip install moved numpy 1.26.4 → 2.5.5 and scipy to 1.18.1 in venv B. The real install must pass
   the venv's constraints (pins-b.txt) so numpy stays put, then re-check UltraShape with numpy 1.26.4.
!! `--low_vram` fails at the pinned commit 5e8dcef: "Cannot generate a cpu tensor from a generator of type cuda"
   (ultrashape/pipelines.py:482 prepare_latents → diffusers randn_tensor; the script builds torch.Generator(device) on
   cuda while the offloaded pipeline reports device cpu). Without the flag it runs.
Run (no --low_vram): `scripts/infer_dit_refine.py --ckpt … --config configs/infer_dit_refine.yaml --image cutout.png
--mesh s42/hier512.glb --steps 30 --octree_res 1024` (defaults num_latents 32768, chunk_size 8000):
- wall time 6 min 31 s on the RTX 3090 (includes ~1 min load), VRAM peak 23,926 MiB of 24,576 — at the limit
  (14.4 GB right after loading). No OOM, no kill (container RAM limit 31 GB).
- "[Info] Voxel count (24327) < Target (32768). Sampling with replacement."
- Output `cutout_refined.glb`: 3,855,372 faces, 69 MB, NOT watertight, same pose/extent as the input mesh
  (bounds within 1–4 % of the coarse mesh).
By eye (close-ups sent to the user): before = no face, blob fur; after = real face (eyes, nose, mouth), hair strands,
hat badges, fur collar spikes, corset lacing, belt, frayed shorts, chain links, crisp tripod and clapperboard.
A very large, obvious gain — this is the "second pass" the user asked for.
Verdict: build Phase B. Open points for the integration: VRAM (24 GB is the edge → needs a fallback ladder, e.g.
num_latents 16384 / octree 768 / chunk 2048, untested), time (6.5 min on a 3090), the low_vram bug, numpy pins,
the output must go through our simplify + repair (not watertight, 3.9 M faces), outline score before/after pending.

## Integrated 二次精修 on a real GPU (2026-11-30, RTX 3090, app code 2e64cf0, `app.py --refine` on the auto run's fine entry, seed 44)
Install step on the pod: OK (cubvh rebuilt, numpy back to 1.26.4, scipy 1.17.1, torch/transformers/diffusers unchanged,
I15/I16 ✔). First attempt exited in 2 s: `--refine` hit the "no password" check → fixed (2e64cf0).
Run: default settings (30 steps, 32768 latents, octree 1024, chunk 8000), no fallback needed.
- total 8 min 56 s: refine 349 s, simplify 3,768,572 → 800,000 faces 68 s, repair + report 63 s
- VRAM peak 17.1 GB by nvidia-smi (15.0 GB torch-allocated) — far below the stand-alone script's 23.9 GB
- output not watertight raw; after repair (155 bad faces, 158 floaters, MeshFix): 798,122 faces, watertight, printable
- outline score 95.7 → 95.9, guard verdict "better"
- UltraShape works with numpy 1.26.4
Constants updated from this: REFINE_MIN_GB 23 → 19 (20 GB cards try the default first; untested on a 20 GB card),
GUESS["ultra"] 450 → 540, doctor VRAM figure 24 → 18.
Still unverified: the reduced setting, the 二次精修 job through the web page behind the RunPod proxy, refining
TripoSG results, self-test rows L11/G10.
