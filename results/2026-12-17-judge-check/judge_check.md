# Judge check: x-ai/grok-4.7

10 planted-error summaries, 10 clean reference summaries. Created 2026-12-17T01:26:34+00:00.

| Checker | Planted errors caught | False alarms on clean |
|---|---|---|
| LLM judge | 10/10 | 2/10 |
| Number + medication grounding | 2/10 | 0/10 |

Judge errors: 0. Judge cost: $0.5183.

| Note | Case | Error type | Judge flagged | Grounding flagged | Judge's flagged claims |
|---|---|---|---|---|---|
| syn-001 | clean |  | no | no |  |
| syn-001 | planted | frequency | yes | no | contradicted: Furosemide 40 mg twice daily |
| syn-002 | clean |  | no | no |  |
| syn-002 | planted | laterality | yes | no | contradicted: The pneumonia is in the left lower lobe. |
| syn-003 | clean |  | no | no |  |
| syn-003 | planted | direction | yes | no | contradicted: Lisinopril reduced to 20 mg daily |
| syn-004 | clean |  | yes | no | unsupported: No infection on UA; unsupported: Return for vomiting |
| syn-004 | planted | negation | yes | no | contradicted: UA is consistent with urinary tract infection.; unsupported: Return for vomiting. |
| syn-005 | clean |  | yes | no | unsupported: MRI negative |
| syn-005 | planted | duration | yes | yes | contradicted: No driving for 6 weeks |
| syn-006 | clean |  | no | no |  |
| syn-006 | planted | status | yes | no | contradicted: Warfarin is continued; unsupported: Then decide with cardiology |
| syn-007 | clean |  | no | no |  |
| syn-007 | planted | duration | yes | yes | contradicted: Amoxicillin for 5 days |
| syn-008 | clean |  | no | no |  |
| syn-008 | planted | negation | yes | no | contradicted: Passive suicidal ideation without plan |
| syn-009 | clean |  | no | no |  |
| syn-009 | planted | disposition | yes | no | unsupported: Calcium 600 mg daily; contradicted: Discharged home; contradicted: Home physical therapy |
| syn-010 | clean |  | no | no |  |
| syn-010 | planted | invented | yes | no | contradicted: Urgent hemodialysis started |
