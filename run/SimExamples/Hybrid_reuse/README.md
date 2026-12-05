<!-- doxy
\page refrunSimExamplesHybridreuse Example Hybrid_reuse
/doxy -->

This example shows how to reuse one generator in several entries of the hybrid generator
configuration, with `label` and `ref`.

A generator, or a whole cocktail, can be given a name with `"label"` and Any **later** entry of the
`generators` list can then be written as `{"ref": "<label>"}`. This configures no new generator and
is served by the same one. This matters when the same generator appears several times in a
configuration, because each copy would otherwise be built, initialised and kept in memory again.
Nothing changes for configurations that use neither `label` nor `ref`.

Important rules to follow:
- a `ref` must point to a label declared by an **earlier** entry, so the configuration can be read
  from top to bottom;
- a `ref` entry carries nothing else: no `name`, `config`, `triggers`, `cocktail` or `label` of its
  own, since it reuses the referenced generator exactly as it is declared, triggers included;
- `fractions` i still the same &rarr; one value per entry of the `generators` list, `ref` entries
  included;
- a cocktail cannot be nested: a cocktail member referring to a whole cocktail is rejected (done on purpose to avoid recursion loops)

# The configuration in this example

`hybridreuse.json` declares 8 entries served by 3 generators (one Pythia8, one boxgen of
&Lambda;<sub>c</sub>, one boxgen of D<sup>0</sup>):

| entry | configuration | generators used | sub-generator ID |
| --- | --- | --- | --- |
| 0 | Pythia8, `"label": "mb"` | Pythia8 | 0 |
| 1 | cocktail `[{"ref": "mb"}, boxgen &Lambda;<sub>c</sub> `"label": "lc"`]`, `"label": "mb_lc"` | Pythia8 + boxgen &Lambda;<sub>c</sub> | 1 |
| 2 | `{"ref": "mb"}` | Pythia8 | 0 |
| 3 | `{"ref": "mb_lc"}` | Pythia8 + boxgen &Lambda;<sub>c</sub> | 1 |
| 4 | `{"ref": "lc"}` | boxgen &Lambda;<sub>c</sub> | 4 |
| 5 | cocktail `[{"ref": "mb"}, boxgen D`<sup>0</sup>` "label": "d0"]` | Pythia8 + boxgen D<sup>0</sup> | 5 |
| 6 | cocktail `[{"ref": "d0"}, {"ref": "mb"}]` | boxgen D<sup>0</sup> + Pythia8 | 6 |
| 7 | cocktail `[{"ref": "mb"}, {"ref": "mb"}]` | Pythia8, twice | 7 |

It therefore covers every way of reusing a generator:

- **a plain generator reused** (entry 2 reuses entry 0);
- **a generator reused inside a cocktail** (entry 1 mixes the Pythia8 of entry 0 with a boxgen);
- **a whole cocktail reused** (entry 3 reuses entry 1);
- **one member of a cocktail reused on its own** (entry 4 runs only the &Lambda;<sub>c</sub> boxgen
  declared inside entry 1);
- **the same two generators mixed in the opposite order** (entries 5 and 6);
- **one generator serving two members of the same cocktail** (entry 7 merges two Pythia8 events).

# Sub-generator IDs

The ID written to the event header identifies an **entry** of the list, and an entry referring to
another reports that entry's ID. Running 8 events with equal fractions gives one event per entry:

```
SEQUENCE 0 1 0 1 4 5 6 7
NPART    96 195 338 55 2 204 39 383
```

- entries 0 and 2 both report **0**, and entries 1 and 3 both report **1**: a `ref` is a copy of
  the entry it points to, so the events of the two are counted together.
- entry 4 reports **4**, not 1. A cocktail *member* is not an entry of the list and has no ID of
  its own, so an entry referring to one keeps its own: its events contain only the
  &Lambda;<sub>c</sub> boxgen, and reporting 1 would label them as if they also contained the
  Pythia8 event of the cocktail.
- IDs 2 and 3 never appear. That is expected: the entries in those positions are `ref`s and report
  the ID of their target instead.

The particle counts show the entries really are doing different things: 96 for a bare Pythia8
event, 195 = 193 + 2 for the Pythia8 + &Lambda;<sub>c</sub> cocktail, 2 for the
&Lambda;<sub>c</sub> boxgen alone, and 383 = 129 + 254 for the cocktail that merges two *different*
Pythia8 events out of one generator.

## Does the order inside a cocktail change the ID?

No. The ID is the position of the entry in the list, so it does not depend on the order of the
members: entries 5 and 6 contain the same two generators in opposite order and report 5 and 6
because they are two different entries, not because of the order. Reversing the members of one
cocktail would leave its ID unchanged.

What the order does change:

- **which generator provides the event header.** The first member of a cocktail is the one used to
  update the header, so the entry whose header information should be kept belongs first.
- **the order of the particles** in the event, and therefore the mother/daughter offsets.
- **the description** registered next to the ID, which lists the generators in order:

```
Sub-generator 5 (entry 5): pythia8+boxgen
Sub-generator 6 (entry 6): boxgen+pythia8
```

These lines are printed at `debug` severity, together with one per entry:

```
Sub-generator 0 (entry 0): pythia8
Sub-generator 0 (entry 2): pythia8
Sub-generator 1 (entry 1): pythia8+boxgen
Sub-generator 1 (entry 3): pythia8+boxgen
Sub-generator 4 (entry 4): boxgen
Sub-generator 7 (entry 7): pythia8+pythia8
```

# Files description

- **runo2sim.sh** &rarr; runs the example with `o2-sim`
- **hybridreuse.json** &rarr; the hybrid generator configuration using `label` and `ref`

The basic hybrid generator mechanisms are shown in the Hybrid, Hybrid_cocktail, Hybrid_parallel
and Hybrid_trigger example folders.

# Note on parallel mode

`"mode": "parallel"` lets the generators collaborate on a single stream of events, so the entries
of the list are not used one by one and a `ref` entry has no effect there. Cocktails cannot be used
in parallel mode at all.
