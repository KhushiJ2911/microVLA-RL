# Astra — independent RECAP bug hunt (read-only)

The RECAP label-flip gate failed in the Stage 1 pilot (mean |a(GOOD) − a(BAD)| ≈ 0.007–0.008 < 0.01 at all lrs;
runs/stage1/pilot-recap-*/training.json). Diagnostic runs/flip-diagnostic.json (log runs/flip-diagnostic.log): raw and
EMA weights alike; GOOD−BAD flat over steps 100–400 while GOOD−NULL grows .005 → .012 and the label-embedding L2(G−B)
grows .11 → .19. Labels: positive rate 34% (success decisions) vs 25% (failures); late phase 50% vs 28%.
The user suspects a script bug. Hunt for one. Trace with file:line:
1. Label creation (methods/recap.py: critic, advantages A = V(t+3) − V(t), thresholds, terminal bootstrap,
   cross-fitting) and the mapping label value → BAD/GOOD constants (methods/recap_policy.py BAD,GOOD,NULL = 0,1,2).
2. Label delivery to training: RecapReplay sample → obs["label"] → collate → batch["label"] → RecapVLA.loss →
   conditioning → RecapModel.time_condition. Does collate keep "label"? Is it the right dtype/device? Are demo labels
   GOOD (1)? Is the label dropout applied only to training? Does the loss actually see per-example labels (not
   e.g. a broadcast first label, or the ContextVar being reset before forward)?
3. Does the label gradient reach label_embed (param group, lr 1e-3, weight decay, freeze mode vision+prefix, AMP
   bf16 casting of the offset)? Is anything that consumes `cond` frozen?
4. Gate measurement (ActionGates.actions, RecapVLA.act, cached_velocity, beta handling): is the label really applied
   during cached Euler sampling at every denoising step?
5. Anything else that would make GOOD vs BAD artificially small (e.g. label applied to only part of the batch,
   labels shuffled relative to observations, offsets misaligned in RecapReplay).
Report each item OK or BUG with evidence. End with one line: NO BUG FOUND, or BUG FOUND with a numbered list.
