# AI Project 1 — Support Ticket Intelligence System

**Track:** Full-Code Path  
**Notebook:** `Full_code_Support_Ticket_Analysis.ipynb`  
**Dataset:** `support_ticket_data.csv` (30 tickets)  
**Submission:** Export notebook to **HTML only** (`.ipynb` is not evaluated)

---

## Project Objective

Build a proof-of-concept AI-powered ticket intelligence system for **ShopNest Global** that:

1. Summarises raw, unstructured support tickets into clean agent-ready summaries.
2. Evaluates summaries using **LLM-as-a-Judge** (measurable quality scores).
3. Generates professional, empathetic customer responses grounded in **ShopNest support policies**.
4. Evaluates responses using **LLM-as-a-Judge**.
5. Compiles all outputs into a single exportable table.

The business case: agents currently spend **2–3 minutes** decoding each ticket; peak volume spikes from ~5,000 to ~15,000 tickets/day. This POC demonstrates AI can improve consistency, speed, and policy compliance at scale.

---

## Master Rubric Checklist

Use this before submission. Every box should be ticked.

### Data Loading
- [ ] Load `support_ticket_data.csv` into a DataFrame
- [ ] Display the data (head, info, shape, sample tickets)

### Summarization
- [ ] Set up an LLM with **rationale** for model choice
- [ ] Set parameters (temperature, max_tokens) with **rationale**
- [ ] Choose prompting technique with **rationale**
- [ ] Write system message with clear rules and output format
- [ ] Generate ticket summaries for all tickets
- [ ] Provide observations based on outputs

### Evaluation for Summarization
- [ ] Set up an LLM with **rationale**
- [ ] Write system message with scoring criteria and rules
- [ ] Generate evaluation scores for all summaries
- [ ] Provide observations based on scores

### Response Generation
- [ ] Set up an LLM with **rationale**
- [ ] Set parameters with **rationale**
- [ ] Choose prompting technique with **rationale**
- [ ] Write system message with correct output format
- [ ] **Embed all four ShopNest policies accurately** in system message
- [ ] Generate customer responses for all tickets
- [ ] Provide observations based on outputs

### Evaluation for Response Generation
- [ ] Set up an LLM with **rationale**
- [ ] Write system message with scoring criteria and rules
- [ ] Generate evaluation scores for all responses
- [ ] Provide observations based on scores

### Output & Compilation
- [ ] Combine ticket ID, raw text, summary, and response into one table
- [ ] Export consolidated file (CSV)

### Business Insights & Recommendations
- [ ] Write actionable business insights
- [ ] Write concrete recommendations

### Notebook / Presentation — Overall Quality
- [ ] Clear structure and flow; markdown narration between code blocks
- [ ] Well-considered, commented code
- [ ] All outputs visible; no errors on clean kernel run
- [ ] Strong conclusion tied to ShopNest business context

---

## Environment Setup

### Files required in project folder

```
project1/
├── Full_code_Support_Ticket_Analysis.ipynb
├── support_ticket_data.csv
├── config.json          # OPENAI_API_KEY + OPENAI_API_BASE
└── project_1.md         # this guide
```

### Install cell (already in notebook)

```python
%pip install pandas==2.2.2 langchain-openai==1.1.12 openai==2.31.0
```

**After install:** Restart kernel, then run all cells from imports onward.

### Imports (already in notebook)

```python
import os
import json
import re
import pandas as pd
from langchain_openai import ChatOpenAI
from openai import OpenAI
```

### API key cell (already in notebook)

Loads `config.json` and sets `OPENAI_API_KEY` / `OPENAI_BASE_URL` environment variables.

### Important: column name mismatch

The CSV uses `support_ticket_desc` but the notebook data dictionary says `support_ticket_text`. After loading, rename:

```python
df = pd.read_csv("support_ticket_data.csv")
df = df.rename(columns={"support_ticket_desc": "support_ticket_text"})
```

---

## Pipeline Architecture

```
CSV → Load & Display → Summarize (LLM) → Evaluate Summary (LLM Judge)
                    → Generate Response (LLM + Policies) → Evaluate Response (LLM Judge)
                    → Compile & Export CSV → Business Insights
```

**Recommended build order:** Setup → Data → Summarization → Summary Eval → Response Gen → Response Eval → Compile → Insights → Export HTML.

---

## Section 1: Data Loading

**Notebook headers:** `# Data Loading` → `## Load the data` → `## Data Overview`

### Rubric: Load the data

```python
# Load the support ticket dataset
df = pd.read_csv("support_ticket_data.csv")

# Align column name with notebook data dictionary
df = df.rename(columns={"support_ticket_desc": "support_ticket_text"})

print(f"Dataset shape: {df.shape}")
```

**Self-check:**
- Shape is `(30, 2)`
- Columns: `support_ticket_id`, `support_ticket_text`
- No null values

### Rubric: Display the data

```python
# Preview first few tickets
display(df.head())

# Data types and non-null counts
df.info()

# Quick sanity checks
print("Unique ticket IDs:", df["support_ticket_id"].nunique())
print("Duplicate IDs:", df["support_ticket_id"].duplicated().sum())
print("\nSample ticket (ID 1):")
print(df.loc[0, "support_ticket_text"])
```

**Optional markdown to add:** Note ticket variety — verbose complaints, shorthand, emojis, formal letters, vague one-liners, off-topic entries.

### Self-verification

| Check | Expected |
|-------|----------|
| Row count | 30 |
| Nulls | 0 |
| Unique IDs | 30 |
| Text column | `support_ticket_text` |

---

## Section 2: Summarization

**Notebook headers:** `# Summarization` through `### Observations`

### Step 2a — Set up an LLM (with rationale)

**Add a markdown cell before the code:**

> We use `gpt-4o-mini` for summarization because it is cost-efficient for batch processing 30 tickets, performs well on extraction tasks, and produces consistent structured output at low temperature.

```python
from langchain_core.messages import SystemMessage, HumanMessage

summarizer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,      # set explicitly; rationale in markdown
    max_tokens=200,
)
```

### Step 2b — Set parameters (with rationale)

**Markdown rationale (required by rubric):**

| Parameter | Suggested value | Rationale |
|-----------|-----------------|-----------|
| `temperature` | `0.2` | Low randomness — summaries must be factual, not creative |
| `max_tokens` | `150–250` | Forces concise output; tickets need 3–5 sentences max |
| `model` | `gpt-4o-mini` | Balance of quality and API cost for 30-ticket batch |

You may define parameters in a separate cell or inline in the LLM constructor — but **explain the choice in markdown**.

### Step 2c — Prompting technique (with rationale)

**Technique:** Zero-shot prompting with a structured system message.

**Markdown rationale:**

> Zero-shot is appropriate because summarization is a straightforward extraction task. The model does not need few-shot examples — clear rules in the system message are sufficient. Few-shot would increase token cost without meaningful quality gain for this dataset.

### Step 2d — System message

```python
SUMMARIZER_SYSTEM_MESSAGE = """
You are a support ticket summarizer for ShopNest Global e-commerce.

Your task: Read a raw customer support ticket and produce a concise summary for a human agent.

Rules:
1. Extract: issue type, order ID (if present), product/item, customer request, urgency.
2. Ignore emotional venting, threats, and irrelevant background — focus on the actionable issue.
3. If order ID is missing, state "Order ID not provided".
4. If the issue is unclear, state what information is missing.
5. Keep the summary to 3–5 sentences maximum.

Output format (use exactly this structure):
Issue Type: <delivery delay | wrong item | payment failure | refund | return | damaged item | other>
Order ID: <SNX-XXXX or Not provided>
Product: <item name or Unknown>
Customer Request: <what they want>
Summary: <2–3 sentence plain-English summary>
"""
```

### Step 2e — Generate ticket summaries

```python
def summarize_ticket(ticket_text: str) -> str:
    """Generate a structured summary for one support ticket."""
    messages = [
        SystemMessage(content=SUMMARIZER_SYSTEM_MESSAGE),
        HumanMessage(content=f"Support ticket:\n{ticket_text}"),
    ]
    response = summarizer_llm.invoke(messages)
    return response.content.strip()

# Generate summaries for all tickets
summaries = []
for _, row in df.iterrows():
    summary = summarize_ticket(row["support_ticket_text"])
    summaries.append(summary)

df["generated_summary"] = summaries

# Show before/after examples for evaluator visibility
for ticket_id in [1, 3, 18]:
    print(f"\n{'='*60}\nTICKET ID: {ticket_id}\n{'='*60}")
    print("RAW:\n", df.loc[df["support_ticket_id"] == ticket_id, "support_ticket_text"].values[0][:500])
    print("\nSUMMARY:\n", df.loc[df["support_ticket_id"] == ticket_id, "generated_summary"].values[0])
```

### Step 2f — Observations (markdown cell)

Write 4–6 bullet points. Example prompts to answer:

- Did the model correctly extract buried order IDs from verbose tickets (e.g., ticket 1: SNX-4421 at the end)?
- How did it handle minimal tickets (ticket 3: "not working. please help.")?
- Did it identify off-topic tickets (ticket 18: DoorDash food delivery)?
- Were shorthand/typos handled (ticket 14: "latop", "charjer")?
- Overall quality: are summaries agent-ready on first read?

**Sample observation starter:**

> The summarizer performed well on verbose tickets by isolating the core issue (e.g., ticket 1 correctly identified wrong Bosch dishwasher model SNX-4421 despite lengthy complaint text). Ticket 3 produced a vague summary reflecting insufficient input. Ticket 18 was flagged as non-ShopNest (food delivery), which is appropriate.

---

## Section 3: Evaluation for Summarization

**Notebook headers:** `# Evaluation for Summarization` through `## Observations`

### Step 3a — Set up an LLM (with rationale)

**Markdown:**

> We use `gpt-4o-mini` (or `gpt-4o` for stricter judging) as the evaluator. The judge must be separate from the generator to avoid self-bias. Temperature is kept low for consistent scoring.

```python
summary_judge_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    max_tokens=300,
)
```

### Step 3b — System message with criteria

**Scoring criteria (1–5 scale):**

| Criterion | Definition |
|-----------|------------|
| **Accuracy** | Does the summary correctly reflect the customer's actual issue, order ID, and request? |
| **Conciseness** | Is it brief without losing essential details? |
| **Clarity** | Can an agent understand the issue on first read without reading the raw ticket? |

```python
SUMMARY_JUDGE_SYSTEM_MESSAGE = """
You are an expert evaluator for ShopNest support ticket summaries.

Score the generated summary against the original ticket on these criteria (1–5 each):
- accuracy: factual correctness of issue, order ID, product, and request
- conciseness: brevity without omitting key details
- clarity: ease of understanding for a support agent

Scoring guide:
5 = Excellent, 4 = Good, 3 = Acceptable, 2 = Poor, 1 = Unacceptable

Respond ONLY with valid JSON in this exact format:
{
  "accuracy": <1-5>,
  "conciseness": <1-5>,
  "clarity": <1-5>,
  "overall": <1-5>,
  "reason": "<one sentence justification>"
}
"""
```

### Step 3c — Generate evaluation scores

```python
def parse_judge_json(raw_text: str) -> dict:
    """Extract JSON object from LLM judge output."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return {"accuracy": 0, "conciseness": 0, "clarity": 0, "overall": 0, "reason": "parse error"}
    return json.loads(match.group())

def evaluate_summary(original: str, summary: str) -> dict:
  messages = [
      SystemMessage(content=SUMMARY_JUDGE_SYSTEM_MESSAGE),
      HumanMessage(content=f"Original ticket:\n{original}\n\nGenerated summary:\n{summary}"),
  ]
  raw = summary_judge_llm.invoke(messages).content
  return parse_judge_json(raw)

# Score all summaries
summary_scores = df.apply(
    lambda row: evaluate_summary(row["support_ticket_text"], row["generated_summary"]),
    axis=1,
)

df["summary_accuracy"] = summary_scores.apply(lambda x: x.get("accuracy", 0))
df["summary_conciseness"] = summary_scores.apply(lambda x: x.get("conciseness", 0))
df["summary_clarity"] = summary_scores.apply(lambda x: x.get("clarity", 0))
df["summary_overall"] = summary_scores.apply(lambda x: x.get("overall", 0))

# Display aggregate scores
print("Average Summary Scores:")
print(df[["summary_accuracy", "summary_conciseness", "summary_clarity", "summary_overall"]].mean())

# Show lowest-scoring ticket for analysis
worst_idx = df["summary_overall"].idxmin()
display(df.loc[[worst_idx], ["support_ticket_id", "support_ticket_text", "generated_summary", "summary_overall"]])
```

### Step 3d — Observations (markdown)

Answer:

- What is the average overall summary score?
- Which ticket scored lowest and why?
- Did accuracy suffer on tickets with missing order IDs (tickets 20, 17)?
- Is the LLM-as-Judge approach producing consistent, auditable scores?

---

## Section 4: Response Generation

**Notebook headers:** `# Response Generation` through `### Observations`

### Step 4a — Set up an LLM (with rationale)

**Markdown:**

> `gpt-4o-mini` is used for response generation. It balances empathetic tone with policy adherence. A separate instance from the summarizer keeps concerns separated.

```python
response_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.6,
    max_tokens=400,
)
```

### Step 4b — Parameters (with rationale)

| Parameter | Suggested value | Rationale |
|-----------|-----------------|-----------|
| `temperature` | `0.5–0.7` | Slightly higher than summarization for natural, empathetic tone |
| `max_tokens` | `300–450` | Enough for greeting, acknowledgment, policy-based resolution, sign-off |

### Step 4c — Prompting technique (with rationale)

**Technique:** Zero-shot + **policy grounding**.

**Markdown:**

> The full ShopNest policy text is embedded in the system message so the model applies correct timelines and resolutions at generation time — not from training memory. This is more reliable than expecting the model to recall policies.

### Step 4d — System message with policies (CRITICAL)

**Copy the block below verbatim into your notebook.** The rubric requires all policies to be embedded accurately.

```python
SHOPNEST_POLICIES = """
1. Refund & Return Policy
- Customers are eligible for a full refund or replacement within 10 days of delivery
- Refund requests raised after 10 days will be reviewed on a case-by-case basis
- Refunds are processed within 5 to 7 business days after the return is picked up and verified
- Digital payments are refunded to the original payment source
- Cash on delivery orders are refunded via bank transfer within 7 business days

2. Delivery Delay Compensation Policy
- If an order is delayed beyond the promised delivery date by more than 3 days, the customer is eligible for a ShopNest voucher of Rs 100
- If the order is delayed beyond 7 days with no resolution, the customer may request a full refund without returning the item
- Customers must be informed of the revised delivery date proactively once a delay is identified

3. Wrong Item / Damaged Item Policy
- If a wrong item or damaged item is delivered, the customer is eligible for a free replacement or full refund
- A pickup of the wrong or damaged item will be arranged within 2 business days of the complaint being raised
- No return shipping cost is charged to the customer in these cases
- Photographic evidence may be requested for damaged item claims before replacement or refund is processed

4. Payment Failure Policy
- If payment is deducted but the order is not confirmed, the amount will be automatically reversed within 3 to 5 business days
- If the reversal does not reflect after 5 business days, the customer should share the transaction reference number for manual investigation
- Customers are advised not to retry payment until the previous deduction is reversed to avoid duplicate charges
"""

RESPONSE_SYSTEM_MESSAGE = f"""
You are a ShopNest Global customer support agent drafting email replies.

Use the ticket summary and original ticket to write a professional, empathetic response.

ShopNest Support Policies (apply the correct policy based on the issue):
{SHOPNEST_POLICIES}

Response rules:
1. Greet the customer warmly.
2. Acknowledge their frustration or concern with empathy.
3. Apply the correct policy with specific timelines and next steps.
4. If order ID or details are missing, politely request them.
5. If the ticket is not related to ShopNest (e.g., third-party delivery), politely clarify scope and offer general guidance.
6. Do not invent policies or timelines not listed above.
7. Sign off professionally as "ShopNest Support Team".

Output format:
- Plain-text email body (no markdown headers)
- 4–8 sentences
"""
```

### Policy-to-ticket quick reference

| Ticket theme | Example IDs | Policy to apply |
|--------------|-------------|-----------------|
| Wrong item | 1, 7, 16 | Policy 3 — replacement within 2 business days pickup |
| Payment failure / duplicate charge | 2, 4, 11 | Policy 4 — reversal 3–5 days; ask for TXN ref |
| Delivery delay / not delivered | 9, 10, 13, 15, 24, 25 | Policy 2 — Rs 100 voucher (3+ days); refund option (7+ days) |
| Damaged / DOA | 14, 22, 23 | Policy 3 — replacement/refund; may request photos |
| Refund not received | 5, 21 | Policy 1 — 5–7 business days after pickup/verification |
| Return window question | 27 | Policy 1 — 10-day window for electronics |
| Address correction / low urgency | 26, 28, 29, 30 | Acknowledge; no specific policy needed — confirm action |
| Off-topic (non-ShopNest) | 18 | Politely clarify; do not fabricate ShopNest order data |

### Step 4e — Generate customer responses

```python
def generate_response(ticket_text: str, summary: str) -> str:
    messages = [
        SystemMessage(content=RESPONSE_SYSTEM_MESSAGE),
        HumanMessage(content=f"Ticket summary:\n{summary}\n\nOriginal ticket:\n{ticket_text}"),
    ]
    return response_llm.invoke(messages).content.strip()

responses = []
for _, row in df.iterrows():
    reply = generate_response(row["support_ticket_text"], row["generated_summary"])
    responses.append(reply)

df["generated_response"] = responses

# Display examples across issue types
for ticket_id in [1, 11, 15, 18]:
    print(f"\n{'='*60}\nTICKET ID: {ticket_id}\n{'='*60}")
    print(df.loc[df["support_ticket_id"] == ticket_id, "generated_response"].values[0])
```

### Step 4f — Observations (markdown)

Address:

- Were correct policies cited with accurate timelines (e.g., ticket 11 → 3–5 day reversal; ticket 1 → 2-day pickup)?
- How did tone adapt to angry vs polite customers?
- Ticket 18 (DoorDash): did the model avoid inventing ShopNest policies?
- Ticket 3 (vague): did the model ask clarifying questions?

---

## Section 5: Evaluation for Response Generation

**Notebook headers:** `# Evaluation for Response Generation` through `## Observations`

### Step 5a — Set up an LLM (with rationale)

**Markdown:**

> Evaluator uses low temperature (`0.1`) because policy compliance scoring must be deterministic — the same response should receive the same score on re-evaluation.

```python
response_judge_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.1,
    max_tokens=300,
)
```

### Step 5b — System message with criteria

**Scoring criteria (1–5 scale):**

| Criterion | Definition |
|-----------|------------|
| **Empathy** | Acknowledges customer feelings appropriately |
| **Policy Accuracy** | Correct policy applied with accurate timelines and terms |
| **Clarity** | Clear next steps; easy for customer to understand |
| **Professionalism** | Appropriate tone; no slang, threats, or unprofessional language |

Include the same `SHOPNEST_POLICIES` text in the judge system message so it can verify compliance.

```python
RESPONSE_JUDGE_SYSTEM_MESSAGE = f"""
You are an expert evaluator for ShopNest customer support responses.

ShopNest Policies for reference:
{SHOPNEST_POLICIES}

Score the generated response (1–5 each):
- empathy: acknowledgment of customer feelings
- policy_accuracy: correct policy, timelines, and resolution steps
- clarity: clear, actionable next steps
- professionalism: tone and language quality

Respond ONLY with valid JSON:
{{
  "empathy": <1-5>,
  "policy_accuracy": <1-5>,
  "clarity": <1-5>,
  "professionalism": <1-5>,
  "overall": <1-5>,
  "reason": "<one sentence justification>"
}}
"""
```

### Step 5c — Generate evaluation scores

```python
def evaluate_response(original: str, summary: str, response: str) -> dict:
    messages = [
        SystemMessage(content=RESPONSE_JUDGE_SYSTEM_MESSAGE),
        HumanMessage(content=(
            f"Original ticket:\n{original}\n\n"
            f"Summary:\n{summary}\n\n"
            f"Generated response:\n{response}"
        )),
    ]
    raw = response_judge_llm.invoke(messages).content
    return parse_judge_json(raw)

response_scores = df.apply(
    lambda row: evaluate_response(
        row["support_ticket_text"],
        row["generated_summary"],
        row["generated_response"],
    ),
    axis=1,
)

df["response_empathy"] = response_scores.apply(lambda x: x.get("empathy", 0))
df["response_policy_accuracy"] = response_scores.apply(lambda x: x.get("policy_accuracy", 0))
df["response_clarity"] = response_scores.apply(lambda x: x.get("clarity", 0))
df["response_professionalism"] = response_scores.apply(lambda x: x.get("professionalism", 0))
df["response_overall"] = response_scores.apply(lambda x: x.get("overall", 0))

print("Average Response Scores:")
print(df[["response_empathy", "response_policy_accuracy", "response_clarity",
          "response_professionalism", "response_overall"]].mean())

# Policy accuracy distribution
print("\nPolicy accuracy score counts:")
print(df["response_policy_accuracy"].value_counts().sort_index())
```

### Step 5d — Observations (markdown)

- Average scores per criterion
- Any tickets with policy_accuracy below 4 — what went wrong?
- Trade-off between empathy and policy strictness on angry tickets (7, 15, 24)
- Is LLM-as-Judge suitable for ongoing quality monitoring at scale?

---

## Section 6: Output & Compilation

**Notebook headers:** `# Output & Compilation` → `## Combine All Outputs into a Single Consolidated Table`

### Rubric requirement

Combine: **ticket ID**, **raw ticket text**, **generated summary**, **generated response**.

```python
# Core columns required by rubric
output_df = df[[
    "support_ticket_id",
    "support_ticket_text",
    "generated_summary",
    "generated_response",
]].copy()

# Optional: include evaluation scores for richer output
score_cols = [
    "summary_overall", "response_overall",
    "response_policy_accuracy",
]
for col in score_cols:
    if col in df.columns:
        output_df[col] = df[col]

display(output_df.head())
print(f"\nTotal records: {len(output_df)}")
```

### Export to CSV

```python
OUTPUT_FILE = "customer_analysis_results.csv"
output_df.to_csv(OUTPUT_FILE, index=False)
print(f"Exported to {OUTPUT_FILE}")
```

### Self-verification

| Check | Expected |
|-------|----------|
| Row count | 30 |
| Required columns present | 4 minimum |
| File created | `customer_analysis_results.csv` |
| Displayed in notebook | `head()` or `display()` visible |

---

## Section 7: Business Insights & Recommendations

**Notebook headers:** `# Business Insights & Recommendations` → `## Business Insights` + `## Recommendations`

Write in **markdown cells** (not code). Use your actual scores and observations.

### Business Insights — template

Fill in with your numbers:

**Operational efficiency**
- Manual ticket decoding takes **2–3 minutes** per ticket; AI summarization reduces this to seconds.
- At 5,000 tickets/day, saving 2 minutes each ≈ **167 agent-hours/day** recovered for resolution work.
- During peak (15,000 tickets/day), savings scale to **~500 agent-hours/day**.

**Quality consistency**
- LLM-as-Judge average summary score: _[your mean]_ / 5
- LLM-as-Judge average response score: _[your mean]_ / 5
- Policy accuracy average: _[your mean]_ / 5
- AI drafts enforce consistent tone and policy application across agents.

**Risk identification**
- Vague tickets (3, 8, 20) require human follow-up — AI flags missing info but cannot resolve alone.
- Off-topic tickets (18) need escalation rules outside policy scope.

### Recommendations — template

1. **Human-in-the-loop deployment:** AI generates summary + draft response; agent reviews and sends. Reduces decode time while keeping humans accountable.

2. **Policy grounding in production:** Embed policies in system prompt (as in this POC) rather than relying on model memory. Update prompt when policies change.

3. **Quality monitoring:** Run LLM-as-Judge on a sample of production tickets weekly; alert when policy_accuracy < 4.

4. **Escalation path:** Auto-route tickets with missing order IDs, off-topic content, or summary_overall < 3 to senior agents.

5. **Peak scaling:** Batch-process tickets during volume spikes; prioritize angry/urgent tickets using sentiment signals from summaries.

6. **Pilot rollout:** Start with one region (e.g., India support queue), measure handle-time reduction and CSAT before global rollout.

---

## Section 8: Notebook / Presentation Quality

Cross-cutting requirements applied to the entire notebook:

### Structure and flow
- Keep all template section headers intact
- Add markdown cells **between** code blocks explaining approach and rationale
- Observations cells must contain written analysis — not placeholders

### Code quality
- Use descriptive variable names: `summarizer_llm`, `summary_judge_llm`, `response_llm`, `response_judge_llm`
- Add inline comments for non-obvious logic (JSON parsing, loops)
- Import `SystemMessage`, `HumanMessage` from `langchain_core.messages`

### Visual appeal / outputs
- Use `display()` for DataFrames
- Show 2–3 before/after examples per major section
- Print aggregate statistics (mean scores, shape, file path)

### Do NOT
- Submit `.ipynb` (HTML only)
- Leave cells unexecuted or with errors
- Skip rubric sections
- Copy solutions from other learners (plagiarism = zero)

---

## HTML Export & Submission

### Step 1 — Clean run

1. **Kernel → Restart & Run All**
2. Confirm no errors
3. Confirm all outputs visible (tables, prints, examples)

### Step 2 — Export to HTML

**VS Code / Cursor:**
- Open Command Palette → `Notebook: Export to HTML`

**Command line (if `nbconvert` installed):**
```bash
jupyter nbconvert --to html "Full_code_Support_Ticket_Analysis.ipynb"
```

**Google Colab:**
- File → Download → Download `.html`

### Step 3 — Verify

- Open the `.html` file in a browser
- Scroll through all sections — outputs must render
- Check that markdown, code, and results all appear

### Step 4 — Submit

- Upload **only** the `.html` file to the LMS
- Filename example: `Full_code_Support_Ticket_Analysis.html`

---

## Pre-Submission Audit

| # | Item | Done? |
|---|------|-------|
| 1 | All rubric sections have code + outputs | ☐ |
| 2 | Rationale markdown for every LLM, parameter, and technique choice | ☐ |
| 3 | All 4 policies embedded verbatim in response system message | ☐ |
| 4 | 30 summaries generated | ☐ |
| 5 | 30 responses generated | ☐ |
| 6 | Summary evaluation scores for all 30 tickets | ☐ |
| 7 | Response evaluation scores for all 30 tickets | ☐ |
| 8 | Observations written for all 4 observation sections | ☐ |
| 9 | Consolidated CSV exported and displayed | ☐ |
| 10 | Business insights and recommendations completed | ☐ |
| 11 | Restart & Run All — no errors | ☐ |
| 12 | HTML exported and verified in browser | ☐ |

---

## Quick Reference — LLM Configuration Summary

| Task | Model | Temperature | Max Tokens | Technique |
|------|-------|-------------|------------|-----------|
| Summarization | gpt-4o-mini | 0.2 | 200 | Zero-shot |
| Summary evaluation | gpt-4o-mini | 0.3 | 300 | LLM-as-Judge |
| Response generation | gpt-4o-mini | 0.6 | 400 | Zero-shot + policy grounding |
| Response evaluation | gpt-4o-mini | 0.1 | 300 | LLM-as-Judge |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| API key error | Check `config.json` paths and env vars |
| Column not found | Rename `support_ticket_desc` → `support_ticket_text` |
| Judge returns non-JSON | Use `parse_judge_json()` with regex fallback |
| pip dependency warning | Restart kernel after install cell |
| Long runtime | 30 tickets × 4 LLM calls = ~120 API calls; expect several minutes |
| Empty observations | Rubric requires written analysis — do not leave placeholders |

---

*Guide aligned to AI_Project_1.docx, AI_Project_1_Rubic.docx, and official ShopNest support policies. Work through sections in order while filling `Full_code_Support_Ticket_Analysis.ipynb`.*
