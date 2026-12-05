\# 🧠 NeuroRoute



\### Self-Optimizing Intelligent LLM Inference Router



!\[Python](https://img.shields.io/badge/Python-3.12-blue)

!\[FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)

!\[Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

!\[Machine Learning](https://img.shields.io/badge/ML-scikit--learn-orange)

!\[Tests](https://img.shields.io/badge/Tests-741%20Passed-brightgreen)



\## Overview



NeuroRoute is an intelligent inference orchestration system that dynamically selects large language models based on query complexity, task type, historical performance and response quality.



Instead of sending every request to a single powerful model, NeuroRoute selects an appropriate inference tier, verifies response quality, escalates when necessary and learns from historical inference outcomes.



\## Problem Statement



Traditional LLM applications often use a single model for every request, regardless of complexity.



This can result in:



\- Unnecessary computational overhead.

\- Excessive token consumption.

\- Increased inference latency.

\- Inefficient model utilization.

\- Poor responses when lightweight models encounter complex tasks.



NeuroRoute addresses these challenges through intelligent, adaptive multi-model orchestration.



\## Key Features



\- Intelligent query complexity analysis.

\- Hybrid heuristic and machine learning classification.

\- Three-tier dynamic model routing.

\- Real-time Groq LLM inference.

\- Automated structural quality verification.

\- Bounded model escalation.

\- Self-optimizing adaptive routing.

\- Persistent SQLite inference analytics.

\- User feedback collection.

\- Estimated inference cost tracking.

\- Interactive Streamlit dashboard.

\- Resumable comparative benchmarking.

\- Offline simulation mode.

\- 741 passing automated tests.



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[User Query] --> B\[Streamlit Dashboard]

&#x20;   B --> C\[FastAPI Backend]

&#x20;   C --> D\[Query Analyzer]

&#x20;   D --> E\[Hybrid ML Classifier]

&#x20;   E --> F\[Routing Decision Engine]

&#x20;   F --> G\[Adaptive Router]

&#x20;   G --> H{Model Selection}

&#x20;   H --> I\[QUICK]

&#x20;   H --> J\[BALANCED]

&#x20;   H --> K\[REASONING]

&#x20;   I --> L\[Groq Inference]

&#x20;   J --> L

&#x20;   K --> L

&#x20;   L --> M\[Quality Verifier]

&#x20;   M --> N{Quality Acceptable?}

&#x20;   N -->|Yes| O\[Final Response]

&#x20;   N -->|No| P{Escalation Available?}

&#x20;   P -->|Yes| Q\[Higher Model Tier]

&#x20;   Q --> L

&#x20;   P -->|No| O

&#x20;   O --> R\[SQLite Analytics]

&#x20;   O --> B

&#x20;   B --> S\[User Feedback]

&#x20;   S --> R

&#x20;   R --> G

```



\## Intelligent Model Routing



| Complexity | Routing Tier | Configured Model |

|---|---|---|

| LOW | QUICK | openai/gpt-oss-20b |

| MEDIUM | BALANCED | qwen/qwen3.8-27b |

| HIGH | REASONING | openai/gpt-oss-120b |



Model identifiers are configurable through environment variables and depend on provider availability.



\## Machine Learning



NeuroRoute uses a TF-IDF and Logistic Regression classifier combined with heuristic complexity analysis.



The hybrid policy conservatively promotes queries when machine learning identifies higher complexity, reducing the risk of under-routing difficult requests.



\### Dataset



\- 600 labelled synthetic training-corpus queries.

\- Three complexity categories.

\- 89 held-out evaluation queries.

\- 60 independent evaluation queries.

\- Template-group-aware dataset splitting.



\### Classification Results



| Classifier | Held-out Accuracy | Independent Accuracy | Independent HIGH Recall |

|---|---:|---:|---:|

| Heuristic | 73.0% | 60.0% | 70% |

| ML-only | 39.3% | 83.3% | 95% |

| Hybrid | 71.9% | 63.3% | 85% |



The hybrid classifier reduces HIGH-complexity under-routing relative to the heuristic on the independent evaluation set, at the expense of additional over-routing.



No classifier dominates both evaluation datasets.



\## Quality Verification and Escalation



NeuroRoute evaluates structural response quality using signals such as:



\- Empty or incomplete responses.

\- Response truncation.

\- Query relevance.

\- Excessive repetition.

\- Code block completeness.

\- Task-specific response coverage.



When quality falls below the configured threshold, eligible requests can be escalated to a higher inference tier.



Quality verification is heuristic and does not guarantee factual correctness.



\## Self-Optimizing Adaptive Routing



The adaptive routing engine learns from historical inference outcomes stored in SQLite.



It considers:



\- Historical quality pass rates.

\- Task type and query complexity.

\- Minimum sample requirements.

\- User feedback.

\- Estimated cost constraints.

\- Configurable historical observation windows.



The system can promote a request to a higher inference tier when sufficient historical evidence supports the decision.



Mock, simulated and failed inference records are excluded from live adaptive learning.



Latency is monitored but is not currently a promotion criterion.



\## Live Benchmark Results



NeuroRoute was evaluated against fixed-model inference strategies using real Groq API calls.



\### NeuroRoute vs Fixed REASONING



| Metric | Fixed REASONING | NeuroRoute |

|---|---:|---:|

| Average latency | 2,971 ms | 2,665 ms |

| Total tokens | 2,482 | 1,931 |

| Structural quality score | 1.00 | 1.00 |

| Quality verification pass rate | 100% | 100% |

| Successful responses | 3/3 | 3/3 |



\### Observed Improvements



\- 10.3% lower average inference latency.

\- 22.2% lower token consumption.

\- Equal measured structural quality.

\- Correct expected routing on all three NeuroRoute benchmark queries.



These measurements are based on three matched live queries from a partial, resumed benchmark.



\### Comparison Across Baselines



| Metric | vs QUICK | vs BALANCED | vs REASONING |

|---|---:|---:|---:|

| Latency change | +33.9% | +49.7% | -10.3% |

| Token change | +9.5% | -9.0% | -22.2% |

| Estimated cost change | +540.4% | -52.4% | +115.2% |

| Structural quality change | +25.0% | 0% | 0% |



Negative values represent reductions.



NeuroRoute demonstrates promising inference efficiency but does not outperform every baseline on every metric. Model-specific pricing can make lower token consumption more expensive.



Estimated costs use a provisional pricing snapshot and do not represent actual API billing.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming Language | Python |

| Backend | FastAPI |

| Frontend | Streamlit |

| LLM Provider | Groq |

| Machine Learning | scikit-learn |

| Feature Extraction | TF-IDF |

| Classification | Logistic Regression |

| Database | SQLite |

| Testing | pytest |

| Development Environment | Kiro |



\## Project Structure



```text

NeuroRoute/

├── backend/

│   ├── main.py

│   ├── config.py

│   ├── analyzer.py

│   ├── inference.py

│   ├── schemas.py

│   ├── quality\_verifier.py

│   ├── adaptive\_router.py

│   ├── providers/

│   ├── ml/

│   └── db/

├── frontend/

│   ├── app.py

│   ├── api.py

│   └── helpers.py

├── data/

├── models/

├── scripts/

├── benchmarks/

├── tests/

├── .streamlit/

├── .env.example

├── .gitignore

├── requirements.txt

└── README.md

```



\## Installation and Setup



\### 1. Create a virtual environment



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



\### 2. Install dependencies



```powershell

python -m pip install -r requirements.txt

```



\### 3. Configure environment variables



```powershell

Copy-Item .env.example .env

```



For real Groq inference, configure the following values in `.env`:



```env

LLM\_PROVIDER=groq

GROQ\_API\_KEY=your\_groq\_api\_key

GROQ\_QUICK\_MODEL=openai/gpt-oss-20b

GROQ\_BALANCED\_MODEL=qwen/qwen3.8-27b

GROQ\_REASONING\_MODEL=openai/gpt-oss-120b

```



Obtain an API key from https://console.groq.com/.



For offline demonstration without API credentials:



```env

LLM\_PROVIDER=mock

```



Never commit API credentials to version control.



\### 4. Start the backend



```powershell

python -m uvicorn backend.main:app --reload

```



API documentation: http://127.0.0.1:8000/docs



\### 5. Start the frontend



Open a separate terminal, activate the virtual environment and run:



```powershell

python -m streamlit run frontend/app.py

```



Dashboard: http://localhost:8501



\## API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | /health | System health |

| POST | /analyze | Query complexity analysis |

| POST | /chat | Intelligent LLM inference |

| GET | /analytics/summary | Inference analytics |

| GET | /analytics/history | Historical requests |

| GET | /analytics/models | Model statistics |

| GET | /analytics/adaptive | Adaptive routing statistics |

| GET | /analytics/benchmark | Benchmark results |

| POST | /feedback | User feedback |



\## Example Queries



LOW complexity:



> What is RAM?



MEDIUM complexity:



> Explain how neural networks work.



HIGH complexity:



> Compare CNN, RNN and Transformers with mathematical reasoning.



Actual model selection may change based on hybrid classification, adaptive routing and quality verification.



\## Testing



Run the automated test suite:



```powershell

python -m pytest -q

```



Latest verified result:



```text

741 passed, 1 warning in 52.61s

```



All 16 final local application verification checks also passed.



\## Benchmarking



Run the offline benchmark:



```powershell

python scripts/run\_benchmark.py

```



Offline results are simulated and must not be interpreted as real inference performance.



Run a small live benchmark:



```powershell

python scripts/run\_benchmark.py --live --max-queries 3 --delay-seconds 15

```



Live execution requires explicit authorization and consumes provider quota.



Analyze saved live results:



```powershell

python scripts/analyze\_benchmark.py benchmarks/results\_live.json

```



\## Privacy and Security



\- API credentials are configured through environment variables.

\- Runtime database files are excluded from version control.

\- Raw user queries and generated responses are not stored in the inference analytics database.

\- Provider errors are handled without intentionally exposing credentials.

\- Benchmark and production learning data are isolated.



\## Current Limitations



\- Small live benchmark sample size.

\- Synthetic classifier datasets with limited domain coverage.

\- Heuristic quality verification rather than semantic correctness evaluation.

\- Potential over-routing by the hybrid classifier.

\- Adaptive learning requires sufficient historical observations.

\- Provider rate limits and model availability.

\- Provisional commercial pricing estimates.

\- No demonstrated universal cost advantage.



\## Future Scope



\- Semantic response quality evaluation.

\- Larger real-world evaluation datasets.

\- Cost-aware dynamic model selection.

\- Multi-provider inference orchestration.

\- Latency-aware adaptive routing.

\- Improved classifier calibration.

\- Production-scale monitoring and deployment.



\## Conclusion



NeuroRoute demonstrates a practical approach to intelligent LLM inference orchestration by combining machine learning, dynamic routing, quality verification, adaptive feedback and measurable performance analytics.



The project provides a working foundation for more efficient and responsive AI inference systems.



\---



\*\*NeuroRoute — Route intelligently. Verify quality. Adapt continuously.\*\*

