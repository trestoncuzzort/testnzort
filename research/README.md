# Leads

Notes collected by search before anything was built: engine bugs that were reported and fixed, and that an
instrument should be able to reproduce on the build before the fix. What became of each of the 60 is in
[`docs/leads.md`](../docs/leads.md).

**These are leads, not results.** Issue numbers, dates and triggers were gathered from the projects' trackers by automated
reading and may be wrong in detail. The ones that have been reproduced are in [`retro/`](../retro), each with a script and
its outcome on the builds before and after the fix; nothing in this folder has been checked beyond that.

- `known-bugs-candidates.json`: 60 candidate cases with the instrument each would need.
- `bugs-*.md`: one line per case, by area.
- `engine-facts.txt`: how each engine is started and driven, and the order its samplers run in.
