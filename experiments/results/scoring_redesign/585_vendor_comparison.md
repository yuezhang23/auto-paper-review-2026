
## Paper 585 — dimension scores

| dimension | deepseek | kimi | qwen | human |
| --- | ---: | ---: | ---: | ---: |
| originality | 6 | 7 | 5 | 3 |
| importance | 7 | 8 | 7 | 7 |
| claims supported | 6 | 6 | 5 | 2 |
| soundness | 5 | 6 | 5 | 2 |
| clarity | 5 | 6 | 5 | 6 |
| community value | 6 | 7 | 6 | 2 |
| prior-work context | 5 | 7 | 6 | 3 |
| **mean** | **5.71** | **6.71** | **5.57** | **3.57** |

### Distance from the human committee

| vendor | MAE | bias | dims within ±1 |
| --- | ---: | ---: | ---: |
| deepseek | 2.43 | +2.14 | 2/7 |
| kimi | 3.14 | +3.14 | 2/7 |
| qwen | 2.29 | +2.00 | 2/7 |

### Evidence and cost

| vendor | model | ledger records | quotes verified | dims grounded | invented ids | context | seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek | `deepseek-v4-pro` | 48 | 63% | 7/7 | 0 | 81,738 ch | 182 |
| kimi | `kimi-k3` | 29 | 100% | 7/7 | 0 | 76,846 ch | 847 |
| qwen | `qwen3.8-max` | 48 | 98% | 7/7 | 0 | 83,359 ch | 315 |
