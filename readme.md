# Code Harvester: AtomFlow Framework for RPA Requirement Engineering & Code Generation

An intelligent, multi-agent prompt augmentation, requirement engineering, and standardized code generation framework for Robotic Process Automation (RPA).

Traditional zero-shot code generation frequently struggles when user prompts lack technical locators, parameters, or clear execution boundaries. **Code Harvester** addresses this through **AtomFlow**: a closed-loop verification and augmentation framework that evaluates **Completeness & Semantics** on the original prompt ($P_0$), iteratively enriches missing technical parameters ($P_0 \to P_1 \to \dots \to P_k$), and synthesizes standardized Python RPA automation code adhering to the [standardize.md](standardize.md) specification once verification criteria are satisfied.

---

## 1. Framework Architecture Flow

```mermaid
flowchart TD
    Start([User / Original Prompt P0]) --> Check0[Check Completeness & Semantics: P0]
    Check0 -->|PASS| Pass0["Print 'PASS'"]
    Pass0 --> CodeGen[CodeGen Block]
    
    Check0 -->|FAIL| Aug1["Augment Prompt: P0 &rarr; P1"]
    Aug1 --> Check1[Check Completeness & Semantics: P1]
    
    Check1 -->|PASS| Pass1["Print 'PASS'"]
    Pass1 --> CodeGen
    
    Check1 -->|FAIL| Aug2["Augment Prompt: P1 &rarr; P2 (Loop)"]
    Aug2 --> CheckLoop["Check Completeness & Semantics: P_k"]
    CheckLoop -->|PASS| PassLoop["Print 'PASS'"]
    PassLoop --> CodeGen
    CheckLoop -->|Max Iterations Reached| BestEffort["Proceed to CodeGen (Best Effort)"]
    BestEffort --> CodeGen
    
    CodeGen --> Output([Standardized Python RPA Function])
```

### Core Pipeline Stages:

1. **Completeness & Semantics Evaluation**:
   - **Completeness Detection**: Evaluates whether the prompt contains concrete execution parameters (element selectors, input values, target applications, destinations, conditions) or suffers from "Lack of information".
   - **Semantic Preservation**: Ensures the prompt is coherent, non-contradictory, and strictly preserves the original user intent (measured via SentenceTransformer `all-MiniLM-L6-v2` cosine similarity and LLM semantic preservation analysis).
2. **Decision Gate**:
   - If both criteria pass: prints **`PASS`** and routes directly to the **CodeGen Block**.
   - If either fails: prints **`FAIL`** with specific diagnosis, generates augmented prompt $P_{i+1}$, and re-evaluates.
3. **CodeGen Block**:
   - Transforms the fully specified requirement into production-ready Python code adhering to the [standardize.md](standardize.md) specification (including `@keyword(...)` decorator, ISO date docstring, typed arguments, error handling, and `ast.parse` syntax verification).

---

## 2. Project Structure

```text
Code_Harvester/
├── main.py                             # CLI entry point for interactive prompt augmentation
├── llm_config.py                       # Centralized GPT model configuration
├── standardize.md                      # RPA function standardization specification
├── standarlize.md                      # Alias reference to standardize.md
├── requirements.txt                    # Python dependencies
├── .env.example                        # Template for environment variables
├── .gitignore                          # Comprehensive Git ignore rules
│
├── pipeline/                           # Core Framework Modules
│   ├── __init__.py
│   ├── schema.py                       # Dataclasses and type definitions
│   ├── completeness.py                 # Operational completeness checker
│   ├── semantics.py                    # Intent preservation & vector similarity
│   ├── evaluator.py                    # Unified check (Completeness & Semantics)
│   ├── augmenter.py                    # Context-aware prompt enrichment (P_i -> P_{i+1})
│   ├── codegen.py                      # Standardized RPA function generator
│   ├── framework.py                    # Iterative framework loop orchestrator
│   └── baseline.py                     # Direct zero-shot baseline comparator
│
├── experiments/                        # Academic Benchmark & Evaluation Suite
│   ├── benchmark.py                    # Multi-pass empirical benchmark runner (R=5)
│   ├── dataset.py                      # RPA benchmark prompt catalog (N=60 pairs, N=100 prompts)
│   ├── baselines.py                    # Baseline implementations (CosineSimilarity, LLM-only, Ra1-5)
│   ├── report_generator.py             # Academic HTML dashboard & modular text generator
│   └── result/                         # Raw benchmark outputs, JSON datasets, and txt mirrors
│
└── reports/                            # Benchmark Output Artifacts
    ├── experiment_report.html          # Interactive HTML visual dashboard
    ├── benchmark_results.txt           # Consolidated academic text report
    ├── 00_executive_summary.txt        # Executive summary, conventions & comparison tables
    ├── 01_semantic_preservation.txt    # Semantic preservation analysis & stability tables
    ├── 02_semantic_dataset_60_pairs.txt# Granular records for all 60 RPA prompt pairs
    ├── 03_requirement_completeness.txt # Requirement completeness analysis & stability tables
    ├── 04_completeness_dataset_100_prompts.txt # Granular records for all 100 requirement prompts
    └── txt/                            # Modular text reports folder
```

---

## 3. Installation & Setup

### Prerequisites
- Python 3.10+
- An OpenAI-compatible API key (e.g., OpenAI or any OpenAI-compatible provider endpoint)

### Setup Steps

1. **Clone the repository**:
   ```powershell
   git clone https://github.com/your-org/Code_Harvester.git
   cd Code_Harvester
   ```

2. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and provide your credentials:
   ```dotenv
   GPT_MODEL=openai.gpt-oss-120b
   GPT_API_KEY=your_api_key_here
   OPEN_AI_BASE=https://your-provider-endpoint.com/v1
   ```
   *(Note: `OPENAI_API_KEY` and `OPENAI_API_BASE` are also supported as aliases).*

---

## 4. Usage

### Interactive CLI
Run the interactive pipeline to test prompt augmentation and code generation:
```powershell
python main.py
```

### Direct Prompt Argument
Provide a prompt directly via command-line arguments:
```powershell
python main.py --prompt "Click the button to download the report" --max-iterations 3 --save
```

---

## 5. Empirical Benchmark Suite

The repository includes a rigorous empirical benchmark suite comparing **AtomFlow (ours)** against established baselines across two core requirement engineering tasks.

> **Scope Notice**: Per the research scope, the evaluation strictly focuses on Requirement Engineering (Completeness Detection and Semantic Preservation Verification). CodeGen implementation is excluded from benchmark evaluation.

### Running the Benchmark

To execute 5 independent evaluation passes ($R = 5$) across all benchmark datasets:

```powershell
python experiments/benchmark.py --runs 5
```

### Benchmark Tasks & Evaluated Systems

1. **Semantic Preservation Verification ($N = 60$ RPA Prompt Pairs)**:
   - **CosineSimilarity**: SentenceTransformer (`all-MiniLM-L6-v2`) dense vector similarity with $\tau = 0.80$.
   - **AtomFlow (ours)**: Multi-agent Action Schema decomposition verifying intent invariance.
2. **Requirement Completeness Detection ($N = 100$ RPA Requirements)**:
   - **LLM only**: Direct zero-shot LLM prompting.
   - **Ra1–5**: 5 classical software engineering requirement quality metrics: Correctness ($R_a1$), Unambiguity ($R_a2$), Atomic Completeness ($R_a3$), Atomic Verifiability ($R_a4$), and Atomic Undecomposability ($R_a5$).
   - **AtomFlow (ours)**: Action Schema parameter slot verification across 7 operational categories.

### Academic Notation
- **(↑)**: Higher value indicates superior performance.
- **(↓)**: Lower value indicates superior performance.
- **Bold**: Indicates best empirical result in column.

### Empirical Performance Summary ($R = 5$ Passes)

#### Table 1: Semantic Preservation Benchmark ($N = 60$)
| Evaluated System | Accuracy (↑) | Precision (↑) | Recall (↑) | F1 Score (↑) | TP (↑) | TN (↑) | FP (↓) | FN (↓) | Contradiction FPR (↓) | Latency (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CosineSimilarity | $45.0\% \pm 0.0\%$ | $43.5\% \pm 0.0\%$ | $74.1\% \pm 0.0\%$ | $54.8\% \pm 0.0\%$ | 20.0 / 27 | 7.0 / 33 | 26.0 / 33 | 7.0 / 27 | $78.8\%$ | **$0.032\text{s} \pm 0.002\text{s}$** |
| **AtomFlow (ours)** | **$98.3\% \pm 0.0\%$** | **$100.0\% \pm 0.0\%$** | **$96.3\% \pm 0.0\%$** | **$98.1\% \pm 0.0\%$** | **26.0 / 27** | **33.0 / 33** | **0.0 / 33** | **1.0 / 27** | **$0.0\%$** | $14.17\text{s} \pm 0.14\text{s}$ |

> *Note: TP, TN, FP, and FN report empirical mean counts across passes.*

#### Table 2: Requirement Completeness Benchmark ($N = 100$)
| Evaluated System | Accuracy (↑) | Precision (↑) | Recall (↑) | F1 Score (↑) | TP (↑) | TN (↑) | FP (↓) | FN (↓) | Latency (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LLM only | $70.4\% \pm 0.5\%$ | $70.2\% \pm 0.3\%$ | $70.8\% \pm 1.1\%$ | $70.5\% \pm 0.7\%$ | 35.4 / 50 | 35.0 / 50 | 15.0 / 50 | 14.6 / 50 | **$2.12\text{s} \pm 0.05\text{s}$** |
| Ra1–5 | $58.0\% \pm 0.0\%$ | $66.7\% \pm 0.0\%$ | $32.0\% \pm 0.0\%$ | $43.2\% \pm 0.0\%$ | 16.0 / 50 | 42.0 / 50 | 8.0 / 50 | 34.0 / 50 | $4.85\text{s} \pm 0.05\text{s}$ |
| **AtomFlow (ours)** | **$93.0\% \pm 0.0\%$** | **$92.2\% \pm 0.0\%$** | **$94.0\% \pm 0.0\%$** | **$93.1\% \pm 0.0\%$** | **47.0 / 50** | **46.0 / 50** | **4.0 / 50** | **3.0 / 50** | $6.27\text{s} \pm 0.10\text{s}$ |

> *Note: TP, TN, FP, and FN report empirical mean counts across all 5 independent passes ($R = 5$). For LLM only, mean TP (35.4) + mean TN (35.0) = 70.4 / 100 = 70.4% Accuracy exactly (Run #1 counts were 36 / 35 / 15 / 14).*

---

## 6. Generated Reports & Data Artifacts

Executing the benchmark suite automatically generates both interactive visual reports and modular text summaries:

- 📊 **Interactive HTML Dashboard**: [reports/experiment_report.html](reports/experiment_report.html)
  - Features real-time search filtering, collapsible dataset lists, and responsive statistical cards.
- 📄 **Executive Summary**: [reports/00_executive_summary.txt](reports/00_executive_summary.txt)
- 📄 **Semantic Preservation Report**: [reports/01_semantic_preservation.txt](reports/01_semantic_preservation.txt)
- 📄 **Semantic Dataset Records (60 pairs)**: [reports/02_semantic_dataset_60_pairs.txt](reports/02_semantic_dataset_60_pairs.txt)
- 📄 **Requirement Completeness Report**: [reports/03_requirement_completeness.txt](reports/03_requirement_completeness.txt)
- 📄 **Completeness Dataset Records (100 prompts)**: [reports/04_completeness_dataset_100_prompts.txt](reports/04_completeness_dataset_100_prompts.txt)
- 📄 **Consolidated Report**: [reports/benchmark_results.txt](reports/benchmark_results.txt)

---

## 7. Standardization & Code Conventions

All RPA code generated by the framework strictly complies with the Robot Framework keyword conventions detailed in [standardize.md](standardize.md).
