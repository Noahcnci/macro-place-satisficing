# Satisficing

Submission for the Partcl / HRT Macro Placement Challenge 2026.

This is a satisficing solution — it satisfies the constraints, and that satisfies us.

## Approach

Shelf-packing (greedy row) placer. Movable hard macros are sorted by descending height and placed left-to-right in horizontal rows. When a macro does not fit in the current row, the next row is started. A 0.001 um gap is inserted between adjacent macros to avoid floating-point edge overlaps.

If fixed hard macros are present, a collision-aware slow path scans row positions and jumps past blocking macros. On the IBM ICCAD04 benchmarks no fixed hard macros exist, so the fast path is always taken.

## Files

- `placer.py` — single-file submission containing the `Satisficing` class

## Usage

```bash
uv run evaluate placer.py --all
```

## Result summary (IBM benchmarks)

- 0 overlaps on all 17 benchmarks
- Total placement runtime < 1 second
- Average proxy cost ~2.1

## Dependencies

- `torch` (standard evaluator image already provides it)
- `macro_place` (provided by challenge repository)
