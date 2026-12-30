# The contract language

A contract is a list of rules. Each rule covers one kind of path, such as `products/*/stock`, and says
where the tool writes, what it writes, and when:

```
products/{a.items[j].sku}/stock := old - sum(a.items[j].quantity)
└───────── address ───────────┘    └──────── expression ────────┘
```

`resiver show contracts.json` prints contracts in this notation.

## Facts

Rules refer to named values that are derived from a call and the state before it:

| Name | Value |
|---|---|
| `a.x`, `a.xs[j]`, `a.items[j].sku` | arguments, elements of list arguments |
| `@(n).f` | field `f` of the record whose identifier is the value of `n` |
| `@(@(a.order_id).user_id).tier` | the same over two references |
| `n.items[j].f`, `n.items[0].f` | fields of the elements of a record list |
| `n.items<f=l>.g` | field `g` of the element whose field `f` equals `l[j]` |
| `n.cards[a.card_id].f` | entry of a map that is keyed by another fact |
| `l*m` | element-wise product of two lists |
| `sum(l)`, `len(l)`, `sorted(l)` | aggregates |
| `p.c.items[j].f` | record list as observed after the call, only inside aggregates |

## Addresses

| Step | Meaning |
|---|---|
| `status` | fixed name |
| `{n}` | value of a fact, for example an identifier |
| `[f = n]` | element of a list whose field `f` equals an argument |
| `[end+j]`, `[end]` | elements appended to a list |
| `[j]` | position in a list |
| `{k}` | every key of an open map such as `options` |
| `<new>` | record created by the call |

An address that contains `j` stands for one path per element.

## Expressions

| Expression | Meaning |
|---|---|
| `"cancelled"` | constant |
| `n` | value of a fact |
| `-n`, `abs(n)`, `3*n` | negation, absolute value, integer multiple of a numeric fact |
| `old + n`, `old - n` | increment, where several elements that hit one path add up |
| `old ++ [n]`, `old ++ l` | append one element, or a list, to a list of scalars |
| `old with n`, `old without n` | insert an element unless it is present, remove an element |
| `not old` | flipped flag |
| `<absent>` | field removed |

A rule may choose between two expressions (`x if condition else y`), may carry a guard (`when condition`)
and may be optional. Conditions are one or two comparisons of facts, joined by `and` or `or`. A rule that
writes a constant to several list elements names the list that determines their number (`for each l`). A
field that no program explains is *opaque*: its presence is checked but not its value, unless it only ever
took a few values.

Several rules may cover the same field if a call writes it in different roles:

```
accounts/{a.source}/balance := old - a.amount
accounts/{a.target}/balance := old + a.amount
```

## Synthesis

1. Changes from all recorded calls are grouped by path, with identifiers and positions replaced by
   wildcards.
2. For every change, all pairs of address and expression that reproduce it are enumerated. Lookups run
   backwards through an index from values to facts, so the cost depends on the number of matching facts
   and not on the size of the language.
3. For every group, the cheapest program whose support is at least `1 - tolerance` becomes the rule. Cost
   grows with operators, reference hops and name length. Other programs with the same support are kept as
   alternatives, and verification accepts any of them. This prevents false alarms when the recordings
   cannot separate two explanations.
4. If no program reaches the threshold, the synthesiser tries, in this order: separate rules per append
   position, two branches on one address, and one rule per target record. What remains is opaque.
5. If a rule would fire on calls where nothing changed, a guard is fitted. If no guard separates the
   cases, an alternative that needs none is used, and otherwise the rule becomes optional.

### Stratified support

A tool with a fault that only appears for longer lists still behaves correctly for lists of length one. If
no program explains all calls, the synthesiser therefore looks for an element-wise program that is exact on
calls with a single element. This recovers the intended effect even if every longer call in the recordings
is wrong. Such rules have `stratified: true` in the JSON file.

## Tuning

`SynthesisConfig` holds the parameters. The ones worth knowing:

- `tolerance` (0.1): share of calls a rule may leave unexplained. Raise it for unreliable recordings. A
  value of 0.3 keeps recall stable with up to 20% faulty calls. A rule stays mandatory only if the change
  is absent in at most half this share of the calls, or a guard explains the absence.
- `min_samples` (10): 20 to 40 calls per tool are a good start. The false-alarm rate falls roughly like
  `1 / (calls + 1)`.
- `relational` (true): without it, rules only use arguments and constants.

`resiver validate` estimates the false-alarm rate of every tool by cross-validation before a contract goes
live.

## Schema hints

`StateSchema` tells identifiers from field names and lists the conventions of a state. `StateSchema.infer`
derives most of it from examples:

- `open_maps`: fields whose keys are data, such as `options: {"color": "red"}`
- `nested_entities`: fields with identifier-keyed sub-records that calls refer to directly
- `references`: `{field: collection}` for foreign keys, needed if identifiers are integers
- `static_collections`: collections that tools never write, such as a product catalogue
- `identifier_pattern`: a regular expression if the default heuristic does not fit your identifiers
