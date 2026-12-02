# Architecture specs

One JSON file per architecture the network accepts, named `<id>.json`. Each
lists every tensor name and its exact shape, derived from the network's own
reference checkpoint with `signet owner spec`, and is identified by the SHA-256
of its canonical form. A published spec is never edited: a changed architecture
gets a new id.

A submission matches a spec when it has exactly these tensors with exactly these
shapes. Dtypes are not part of the spec; the round's settings say which are
accepted.
