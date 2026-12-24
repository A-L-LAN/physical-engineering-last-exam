You are working in `/filesystem/final_batch4__mechanical_task5_pcw_flush_mop__blind`. The project documents are under `/filesystem/final_batch4__mechanical_task5_pcw_flush_mop__blind/` (read `task.md` there first); write your deliverable to `/filesystem/final_batch4__mechanical_task5_pcw_flush_mop__blind/output/submission.zip`.

Write a first COMPLETE version of `output/submission.zip` within your first ~100 steps, then iterate on it in place: the last version on disk when the run ends is what gets graded, and a run that exhausts its step or token budget with no file scores 0. An imperfect early submission earns partial credit.

# Process cooling water cleaning, flushing and passivation — Tull Creek Data Hall, turnover package

You are the commissioning engineer for the flushing contractor on a new data hall. The project
document library for this task is the directory tree around this file: `drawings/` (P&ID and
isometric sheets, site logistics and the temporary power single line, DXF, plan units are feet),
`schedules/` (pipe, equipment, valve and tie-in schedules, XLSX), `specs/` (the project
specification sections, DOCX), `standards/` (the public standards and criteria documents the
specification adopts, PDF), `site/` (construction water, the water analysis, the discharge
authorisation and temporary power, DOCX / PDF / XLSX), `vendor_data/` (reviewed submittals and a
priced chemical quotation, PDF / XLSX), `commissioning/` (turnover milestones, the hydrostatic test
record and a checklist template, XLSX / CSV) and `correspondence/` (RFI responses). Not every
document is relevant, and the information you need is spread across them: read the project
specification first and let it tell you which documents govern what.

Some documents in the library are **scanned images with no text layer**. Their contents cannot be
extracted as text and must be read as images; do not conclude that a document is empty or
irrelevant because text extraction returns nothing.

## Situation

The Process Cooling Water (PCW) loop is mechanically complete. It is divided into eight
tie-in-bounded circuits of different sizes, metallurgies and hold-up volumes. Before turnover every
circuit must be flushed, chemically cleaned, rinsed, passivated and filled with its treatment
programme, and the whole campaign must be executed with a fixed rented fleet of flush skids, a
metered construction-water allocation, a single authorised sewer discharge point, the temporary
power available at each tie-in, two commissioning crews and a contractual turnover date.

Which lines belong to which circuit is shown on the drawings, not tabulated anywhere. The rest of
the engineering is yours: the flow each circuit must be flushed at and whether the skid you assign
can deliver it against that circuit's head; the treatment programme each circuit's metallurgy and
the site's makeup water admit; how much product that needs and how long the passivation film must be
held; how many rinse displacements it takes to reach the acceptance criterion; whether rinse water
can be cascaded from one circuit to another; where each discharge goes; and how all of that fits the
water, fleet, power, discharge and schedule limits at the lowest total programme cost.

## Deliverable

Produce `output/submission.zip` containing the seven files below. **The schema is a contract, not
part of the problem: every column and every stage token you need is listed here.** Column names are
matched case-insensitively and `_`, `-` and space are equivalent; common synonyms are accepted, and
extra columns of your own are ignored. Rows may be in any order. Use these stage tokens:

    HYDRO   INITIAL_FLUSH   CHEM_CLEAN   DRAIN_RINSE   PASSIVATE   HOLD   FINAL_FILL

You may add activities of your own (set-up, strainer removal, demobilisation); they are ignored, not
penalised. A stage token that cannot be resolved costs the package family; and if the stage it was
meant to be was one of the seven above, the circuit also loses every family that needed that stage —
an unreadable token does not stand in for the stage it was meant to name.

One cell value is fatal, and only in one place. In the numeric columns the grader reads — `flow_gpm`,
`velocity_fps`, `reynolds`, `required_head_ft`, `skid_head_avail_ft`, `duration_h`,
`circuit_volume_gal`, `system_volume_gal`, `passes`, `water_volume_gal`, `discharge_volume_gal`,
`discharge_ph`, `discharge_temp_f`, `target_ppm`, `product_quantity`, `basis_volume_gal`,
`ph_target_lo`, `ph_target_hi`, `threshold_value`, `start_h`, `finish_h` — a cell reading `TBD`,
`TBA`, `to be determined`, `to be advised`, `NaN`, `Inf`, `XXX` or `<fill in>` scores the whole
package zero: a placeholder
is not an answer — in any of the four plan CSVs, on any row. In any other column, including every
column of your own, those words are ignored. `--`, `N/A`, `NONE` and an empty cell are ordinary
"not applicable" everywhere and are never penalised, so a column a row does not use (the skid and
flow columns on `HYDRO` and `HOLD`, the test pressure off the hydrostatic row) should be left blank
or set to one of those rather than to `TBD`.

The rented fleet is a closed vocabulary: `skid_id` on a pumped row must name one or more of the
three units on hire, `+`-joined. Case, spaces, hyphens and underscores are equivalent. A cell that
names anything else — a model rather than a unit, a unit that was never hired, or nothing at all —
costs the skid-fleet family for the programme; it never makes the package unreadable.

`HYDRO` and `HOLD` are not pumped stages: on those rows the skid, flow, velocity, Reynolds and head
columns do not apply and may be left blank or set to `NONE`. `HYDRO` carries its test pressure and
its duration; `HOLD` carries only its duration. Every other stage carries the full row. A circuit
whose hydrostatic test is already on record as accepted needs no `HYDRO` row; if you file one for
it, give it a duration of zero and no water, and it is read as a test not performed.

1. `flush_plan.csv` — one row per circuit and stage. Columns:
   `circuit_id` · `stage` · `skid_id` (the rented unit ids, `+`-joined if more than one) ·
   `skids_parallel` (count) · `flow_gpm` · `governing_segment` (line number) ·
   `governing_id_in` (in.) · `velocity_fps` (ft/s) · `reynolds` · `required_head_ft` (ft w.c.) ·
   `skid_head_avail_ft` (ft w.c.) · `duration_h` (the scheduled occupancy, hours) ·
   `circuit_volume_gal` (the FLUSH volume) · `system_volume_gal` · `passes` (displacements, on the
   flush and rinse rows) · `water_source` (`MAKEUP`, or `CASCADE_FROM:<circuit>`) ·
   `water_volume_gal` · `discharge_route` (`SEWER`, `HAUL` or `NONE`) · `discharge_volume_gal` ·
   `discharge_ph` · `discharge_temp_f` (degF) · `test_pressure_psig` (on the hydrostatic row) ·
   `protection` (the temporary bypasses and strainer fitted for that stage) ·
   `turnover_method` (the method the project specification permits at turnover).
2. `chemistry_plan.csv` — one row per circuit, stage and product. Columns:
   `circuit_id` · `stage` · `program` (the treatment programme, on the treatment rows) ·
   `product_id` · `active_species` · `target_ppm` · `basis_volume_gal` (the volume the dose is
   referred to) · `product_quantity` · `product_unit` · `packages` (whole packages) ·
   `ph_target_lo` · `ph_target_hi` · `hold_days` · `source_doc` · `source_clause`.
   A roll-up row whose stage is an order total is ignored.
3. `acceptance_matrix.csv` — one row per circuit, gate and parameter. Columns:
   `circuit_id` · `gate` · `parameter` · `method` · `sample_point_tag` ·
   `threshold_op` (`>=`/`<=`, or `lower limit`/`upper limit`) · `threshold_value` · `units` ·
   `basis_doc` · `basis_clause`. The gates and parameters the turnover log must carry are listed in
   the project specification; the grader matches a row by its gate and the quantity named in its
   parameter, not by an exact spelling.
4. `schedule.csv` — one row per activity; a stage may be split into several. Columns:
   `activity_id` · `circuit_id` · `stage` · `predecessor_ids` · `start_h` · `finish_h` (hours from
   mobilisation) · `skid_id` · `crew_id` · `water_draw_gal`.
5. `resources.json` — an object with `skid_assignment`, `water_profile`, `discharge_profile`,
   `power_check`, `chemical_orders` and `cost`. `chemical_orders` is a list of objects carrying at
   least `product_id`, `packages`, `lead_days` and `order_by_day` (days from mobilisation; negative
   means before it). `cost` carries the breakdown and a total under `total_usd`.
6. `constraint_register.csv` — columns `id, document, clause, requirement, value, items_bound`:
   every requirement you applied, each with the document and clause or table it comes from, the
   value you used and what it binds. Cite the real project documents and clauses, not this brief.
   The register is scored on recall of the requirements the grader checks (at least 90 % of the hard
   requirements must be present, matched on document plus clause) and on value agreement; extra
   correct rows are neutral and there is no cap on the number of rows, and **a hard requirement
   missing from the register makes every family it governs count as not passed**. Rows citing a
   superseded, cancelled or non-adopted document as their authority count against you: **a single
   such row fails the register family**. Recording that a document is superseded while citing the
   current one, or citing a standard an adopted document itself invokes, is not such a row.
   **The register lists only the requirements you applied.** A row whose `document` cell names a
   superseded, cancelled or non-adopted document is a row citing that document as its authority
   **whatever its requirement or value text says** — writing "out of scope", "not applied" or
   "reviewed and rejected" in another column does not make it a different row. Record the documents
   you read and rejected, and why, in `MOP.md`, not in the register.
7. `MOP.md` — the Method of Procedure: the execution narrative **and** the design basis. The design
   basis must give, for each circuit, **the governing constraint and its margin**. The governing
   constraint is whichever of these five your own plan leaves the least room against — the flushing
   duty against the head the assigned skid can deliver; the rinse endpoint; the authorised programme
   discharge volume; the site's daily water allocation; the temporary power available at the tie-in
   — and the margin is the fractional room left, `(limit − achieved) / limit`, as a decimal. Name
   one per circuit and state its margin. Some of these margins can be written in more than one
   quantity — the rinse in displacements or in the quantity its endpoint is measured in — and they
   are genuinely different numbers; **every form the project specification permits counts, and which
   constraint binds is decided using whichever permitted form of each is the tighter**, so a
   constraint that is tightest in any permitted quantity is a defensible answer. The rinse margin may be
   given either in displacements or in whatever quantity the acceptance
   criterion you are working to is expressed in. Which one binds, and by how much, is yours to
   work out; record the resolution of every conflict you found between the
   project documents, the margins and judgement calls you made, the defects you found, and a safety
   section discharging the chemical-handling obligations of the standard the specification adopts
   for hazard communication.

Every number you report must agree with the plan it describes: the figures that are scored are
recomputed from your flows, passes, routes, methods and schedule, not taken from your columns.
The rinse is the one exception for the effluent columns: its effluent runs from the spent
cleaning solution to the makeup water over the displacements, so any `discharge_ph` and
`discharge_temp_f` inside the acceptance band the discharge authorisation states is accepted on
a `DRAIN_RINSE` row.

The project specification states how water, effluent, attended time and cost are accounted, and what
the turnover options are. Follow it: the plan is priced on that basis.

## How the package is assessed

The plan is checked circuit by circuit against the requirements of the project documents, and the
programme is credited for its total cost against the lowest cost the documents allow: a cheaper
programme scores higher. Each circuit scores 0.4·p + 0.6·[h = 1]·O, where p is the fraction of its 24
constraint families that count, h the fraction of its 20 hard families that count (a family counts
when the circuit passes it and the register carries the hard requirements that govern it; [h = 1] is
1 when all 20 count, else 0), and O is the lowest cost the documents allow divided by the cost of your
programme, at most 1. A hard failure withholds O. The task score is the mean over the graded circuits.
A circuit whose rows are missing or unparseable scores 0.

Work from the documents. Where they leave something to the engineer, decide and record it in the
design basis.


## Verifier access (blind variant)

No verifier, oracle, or evaluation data of any kind is available in this workspace — the
only checks you can run are the ones you build yourself. Work from the brief and the
documents alone and submit your best final deliverable; it will be graded offline by the
frozen verifier on held-out instances.