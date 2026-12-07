# Golden set — manual review checklist

Status: **NOT REVIEWED**. The golden set has been selected by script
(`ml/select_golden.py`, fixed seed 42) but no human has checked the labels
yet. Until this checklist is completed, no result may be described as
"hand-checked" or "manually verified".

Review procedure (for the owner):

1. Run `make data` then `python -m ml.select_golden <bgl.log>`.
2. Open `data/golden.json`; for each row compare `text` against the
   corresponding line in the source BGL file and the Loghub BGL label
   documentation.
3. Confirm `final_label` (after `classes.json` mapping) matches the alert
   category in the raw line. Note any disagreement in a review notes file;
   do not edit `golden.json` labels in place.
4. When all 300 rows are checked, set `"reviewed": true` in a commit signed
   by the owner, and record the date here.

- [ ] All 300 rows checked against source labels
- [ ] Disagreements logged
- [ ] `reviewed` flipped to true by the owner
- [ ] Date recorded: ____________
