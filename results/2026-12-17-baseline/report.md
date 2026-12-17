# Run 2026-12-17-baseline

10 notes. Created 2026-12-17T01:02:26+00:00.

## Quality

| Model | Judge: faithful | Judge: claims supported | Judge: contradicted | Judge: plan coverage | Num grounding | Med grounding | Dx recall | Med recall | Plan recall* | Format ok |
|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-6.2-sol | 0.800 | 0.987 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.723 | 1.000 |
| google/gemini-4-hydrogen | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.897 | 1.000 |
| qwen/qwen4-max | 0.800 | 0.991 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.815 | 1.000 |
| deepseek/deepseek-v4.1-flash-1214 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.810 | 1.000 |
| openai/gpt-6-luna | 0.700 | 0.970 | 2 | 0.947 | 1.000 | 1.000 | 0.975 | 1.000 | 0.687 | 1.000 |

*Plan recall is exact string matching on annotated plan items and aliases, so it is a lower bound.

Judge: x-ai/grok-4.7. Judge cost $1.1836, 0 judge errors. "Faithful" means every claim was supported.

## Cost and speed

| Model | Words | p50 s | p95 s | $/note | $ total | Errors |
|---|---|---|---|---|---|---|
| openai/gpt-6.2-sol | 87 | 2.46 | 3.17 | 0.00212 | 0.0212 | 0 |
| google/gemini-4-hydrogen | 110 | 12.23 | 18.19 | 0.01906 | 0.1906 | 0 |
| qwen/qwen4-max | 120 | 6.03 | 8.80 | 0.00253 | 0.0253 | 0 |
| deepseek/deepseek-v4.1-flash-1214 | 76 | 3.88 | 9.32 | 0.00017 | 0.0017 | 0 |
| openai/gpt-6-luna | 67 | 2.04 | 2.72 | 0.00013 | 0.0013 | 0 |
