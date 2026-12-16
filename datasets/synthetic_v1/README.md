# synthetic_v1

Synthetic clinical notes written for this project. They do not describe real
patients and contain no names, dates of birth, record numbers or other identifiers.

One note per line in `notes.jsonl`. Fields:

- `id`, `source` (`synthetic`), `specialty`, `note_type`
- `text`: the note
- `key_facts`: hand-annotated diagnoses, medications (name, dose, route, frequency)
  and plan items. `aliases` list other strings that count as a mention.
- `reference.text`: a reference summary; `reference.reviewed` is `false` until it has
  been checked by hand.

Current size: 10 notes, 32 medications, 10 specialties. Target: 30-50 notes.
