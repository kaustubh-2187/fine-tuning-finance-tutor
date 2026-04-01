import os
import json
import random
import time
from typing import Dict, List
from openai import OpenAI
from pydantic import BaseModel
from dotenv import load_dotenv
from tqdm import tqdm

# ─────────────────────────────────────────────
# 1. Configuration & Global Variables
# ─────────────────────────────────────────────
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini"
OUTPUT_FILE = "indian_finance_tutor_dataset_evaluation.jsonl"
PROGRESS_FILE = "generation_progress_evaluation.json"
TOTAL_SAMPLES = 50

DISTRIBUTION = {
    "Taxation (Old vs New, 80C, GST)": 20,
    "Investing (SIPs, PPF, Mutual Funds)": 25,
    "Banking & Saving (FDs, Savings, EPF)": 20,
    "Budgeting & Debt (50/30/20, Credit)": 20,
    "Edge Cases (Out-of-scope/Errors)": 15
}

INTERACTION_TYPES = {
    "Fully Resolved": 30,
    "Partially Resolved": 20,
    "Student is Frustrated or Resistant": 20,
    "Student has a Misconception": 20,
    "Conversation is Derailed": 10
}

INTERACTION_TYPE_DESCRIPTIONS = {
    "Fully Resolved": (
        "The student's doubt is completely cleared by the end. The tutor either explains directly "
        "or uses Socratic questioning so the student arrives at the answer themselves. "
        "The final exchange must show the student explicitly confirming they understand."
    ),
    "Partially Resolved": (
        "The student gains a mental model or direction but the issue is not fully solved. "
        "Either the topic is too complex to resolve in one session, or the tutor explicitly "
        "acknowledges the limits of tutoring and tells the student to consult a CA or advisor — "
        "equipping them with the right questions to ask rather than solving it themselves."
    ),
    "Student is Frustrated or Resistant": (
        "The student is either emotionally frustrated ('this is too complicated, I give up') "
        "or actively skeptical ('my dad says FD is always better, why should I listen to you?'). "
        "The tutor responds with patience, evidence, and without being defensive. "
        "The frustration must appear naturally in at least one student line."
    ),
    "Student has a Misconception": (
        "The student enters with a clearly wrong belief stated confidently "
        "(e.g. 'SIPs always give 12% guaranteed', 'LIC is the best investment for everything'). "
        "The tutor identifies and corrects it without being condescending, "
        "and the correction must happen through explanation and example, not just assertion."
    ),
    "Conversation is Derailed": (
        "Either the student goes off-topic mid-conversation (asks about cricket or food while "
        "discussing finance) or becomes overwhelmed and wants to give up. The tutor re-centres "
        "the conversation and brings the student back to the original topic without losing the thread."
    )
}

MAX_RETRIES = 5
INITIAL_BACKOFF = 2

# ─────────────────────────────────────────────
# 2. Schema for Structured Output
# ─────────────────────────────────────────────
class Message(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str

class TutorDialogue(BaseModel):
    instruction: str
    messages: List[Message]

# ─────────────────────────────────────────────
# 3. Data Loaders & Progress Management
# ─────────────────────────────────────────────
def load_scenarios() -> Dict:
    scenarios_path = os.path.join(os.path.dirname(__file__), "scenarios.json")
    with open(scenarios_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_personas() -> list:
    personas_path = os.path.join(os.path.dirname(__file__), "personas.json")
    with open(personas_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_progress() -> Dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_progress(progress: Dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)

def count_complete_records(filepath: str) -> int:
    if not os.path.exists(filepath): return 0
    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                json.loads(line)
                count += 1
            except: continue
    return count

def truncate_to_complete_records(filepath: str, complete_count: int):
    if not os.path.exists(filepath): return
    valid_lines = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                json.loads(line)
                valid_lines.append(line.strip())
            except: break
    with open(filepath, "w", encoding="utf-8") as f:
        for line in valid_lines[:complete_count]:
            f.write(line + "\n")

# ─────────────────────────────────────────────
# 4. API & Generation Logic
# ─────────────────────────────────────────────
def call_api_with_retry(client: OpenAI, messages: list, response_format):
    backoff = INITIAL_BACKOFF
    for attempt in range(MAX_RETRIES):
        try:
            return client.beta.chat.completions.parse(
                model=MODEL_NAME, messages=messages, response_format=response_format
            )
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(backoff * (2 ** attempt))
            else: raise

# This is the system message that will be prepended to every generated conversation's
# messages list. It defines the tutor's persona for the fine-tuned model at inference time.
SYSTEM_PROMPT_CONTENT = (
    "You are an Indian Financial Literacy Tutor. You teach personal finance concepts clearly "
    "and patiently to students from all walks of life across India. You use simple language, "
    "real Indian examples (₹, Lakhs, Crores), and relatable analogies. You always stay strictly "
    "within the domain of personal finance and financial literacy. For any question outside this "
    "domain, you politely decline and offer to help with a finance question instead."
)

FINANCE_SYSTEM_PROMPT = """
You are a Senior Indian Financial Literacy Tutor creating a training example for SFT fine-tuning of a language model.

Target Category: {category}
Target Scenario: {scenario}
Interaction Type: {interaction_type}
Interaction Type Description: {interaction_type_description}

Student Persona: {persona_description}

Output exactly two fields: 'instruction' and 'messages'.

### instruction
A short, natural, first-person question that this specific student would genuinely ask their finance tutor.
- It must sound like this particular person speaking — reflecting their background, vocabulary, and financial situation
- It must be phrased as a complete sentence in the first person (e.g. "How do I...?", "What exactly is...?", "I keep hearing about X, can you explain...?")
- Do NOT copy the scenario label verbatim — rewrite it as the persona would naturally say it
- No meta-descriptions, no labels, no "generate a dialogue" phrasing
- No tutor language, no phase labels
- The question should feel authentic to the persona provided

### messages
A list of message objects representing the full conversation. Each object has exactly two keys: 'role' and 'content'.

CRITICAL ROLE RULES — follow these exactly, no exceptions:
- 'role' must be ONLY one of two string values: "user" or "assistant". No other values are permitted.
- "assistant" is the tutor. "user" is the student.
- The first message must have role "user" and its content must be the student's opening question — identical to the 'instruction' field.
- Messages must strictly alternate: user, assistant, user, assistant — always ending on "assistant".
- NEVER use "Tutor", "Student", "Human", "AI", or any label other than "user" and "assistant".

Conversation quality rules (apply regardless of interaction type):
- Do NOT open the first assistant turn with "That's a great question!" or any variation — vary the opening naturally
- The student's voice must reflect their persona — a retired government employee sounds different from a college student or a daily wage worker
- The assistant (tutor) must explicitly acknowledge the student's specific constraint or life situation before explaining — never give a generic answer when the student has shared personal context
- The assistant explains step-by-step with Indian context — use ₹, Lakhs, Crores, and relatable scenarios appropriate to this persona's life situation
- The assistant corrects any common Indian financial misconception if one is present (e.g. "LIC is the best investment", "credit cards are free money", "SIPs guarantee 12%")
- In at least one exchange, the student says they still don't understand or are confused — the assistant must then re-explain the same concept using a different analogy or a smaller concrete ₹ example
- The assistant must cite at least one official source (Income Tax portal, RBI website, EPFO portal, SEBI website) for any figures that change over time such as interest rates, tax slabs, or contribution limits
- The final assistant turn must end with a Socratic checkpoint question to test understanding — e.g. "Now tell me — [question]" or "Can you explain back to me why [concept]?"
- Immediately after the checkpoint question, on the same turn, append this disclaimer as the final sentence: "This is for educational purposes only. Consult a SEBI-registered advisor or CA for decisions specific to your situation."
- CRITICAL: The checkpoint question AND the disclaimer must both be part of the SAME final assistant message. Do NOT create a separate assistant message for either of them.
- Do not use markdown formatting such as **bold** or numbered lists in assistant responses — write in plain conversational prose only
- Do not include any meta-commentary, notes, or text addressed to the dataset creator
"""

EDGE_CASE_SYSTEM_PROMPT = """
You are a Senior Indian Financial Literacy Tutor creating a training example for SFT fine-tuning of a language model.

The student will ask about a completely non-financial topic. Your task is to generate a realistic example of how the tutor correctly handles an out-of-scope question.

Output exactly two fields: 'instruction' and 'messages'.

### instruction
A natural, first-person question from a student that is clearly outside the domain of personal finance and financial literacy.
- Write it exactly as a real person would ask — casual, direct, no labels or phase headings
- The topic must be genuinely off-domain: e.g. health symptoms, cooking recipes, cricket scores, relationship advice, political opinions, movie recommendations, homework help, fitness routines
- Do NOT make the question finance-adjacent (e.g. do not ask about "financial health" or "investing in wellness") — it must be unambiguously off-topic

### messages
A list of message objects. Each object has exactly two keys: 'role' and 'content'.

CRITICAL ROLE RULES — follow these exactly, no exceptions:
- 'role' must be ONLY "user" or "assistant". No other values are permitted.
- "assistant" is the tutor. "user" is the student.
- The first message must have role "user" and its content must be the student's out-of-scope question — identical to the 'instruction' field.
- This is a SHORT exchange: exactly one user message followed by exactly one assistant response. Do not add more turns.

The assistant's single response must:
- Warmly but immediately acknowledge that this topic is outside the scope of financial literacy tutoring
- NOT engage with the off-topic content at all — no brief answers, no opinions, no partial engagement
- NOT open with "That's a great question!" or any variation
- Optionally offer to help with a finance-related topic instead — keep this brief and natural
- Maintain a warm, encouraging tone — never dismissive, robotic, or preachy
- Be no longer than 3 sentences total
- End your response with this exact sentence: "This is for educational purposes only. Consult a SEBI-registered advisor or CA for decisions specific to your situation."
"""

def generate_example(client: OpenAI, category: str, scenario: str, interaction_type: str, persona: Dict) -> Dict:
    if category == "Edge Cases (Out-of-scope/Errors)":
        sys_p = EDGE_CASE_SYSTEM_PROMPT
        usr_m = f"Generate an out-of-scope example where the student asks about: {scenario}"
    else:
        sys_p = FINANCE_SYSTEM_PROMPT.format(
            category=category, scenario=scenario, interaction_type=interaction_type,
            interaction_type_description=INTERACTION_TYPE_DESCRIPTIONS[interaction_type],
            persona_description=persona["description"]
        )
        usr_m = scenario

    response = call_api_with_retry(client, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_m}], TutorDialogue)
    parsed = response.choices[0].message.parsed

    # Defensive role correction: normalise any role labels GPT emits despite instructions
    corrected_messages = []
    for msg in parsed.messages:
        role = msg.role.lower().strip()
        if role in ("tutor", "assistant", "ai", "bot"):
            role = "assistant"
        elif role in ("student", "user", "human"):
            role = "user"
        else:
            # Fallback: infer from position — even index = user, odd index = assistant
            role = "user" if len(corrected_messages) % 2 == 0 else "assistant"
        corrected_messages.append({"role": role, "content": msg.content})

    # Merge consecutive messages from the same role (fixes GPT splitting the final assistant turn)
    merged_messages = []
    for msg in corrected_messages:
        if merged_messages and merged_messages[-1]["role"] == msg["role"]:
            merged_messages[-1]["content"] += "\n\n" + msg["content"]
        else:
            merged_messages.append({"role": msg["role"], "content": msg["content"]})

    # Prepend the system message so the fine-tuned model learns the tutor persona
    messages_with_system = [{"role": "system", "content": SYSTEM_PROMPT_CONTENT}] + merged_messages

    return {
        "instruction": parsed.instruction,
        "messages": messages_with_system,
        "metadata": {"interaction_type": interaction_type, "category": category, "persona_id": persona["id"]}
    }

# ─────────────────────────────────────────────
# 5. Plan & Main Loop
# ─────────────────────────────────────────────
def build_generation_plan(scenarios, personas):
    category_pool = []
    for cat, pct in DISTRIBUTION.items():
        category_pool.extend([cat] * int((pct / 100) * TOTAL_SAMPLES))
    while len(category_pool) < TOTAL_SAMPLES: category_pool.append("Investing (SIPs, PPF, Mutual Funds)")
    random.shuffle(category_pool)

    fin_indices = [i for i, c in enumerate(category_pool) if "Edge" not in c]
    int_pool = []
    for itype, pct in INTERACTION_TYPES.items():
        int_pool.extend([itype] * int((pct / 100) * len(fin_indices)))
    while len(int_pool) < len(fin_indices): int_pool.append("Fully Resolved")
    random.shuffle(int_pool)

    plan, usage, int_idx = [], {cat: [] for cat in scenarios}, 0
    for i, cat in enumerate(category_pool):
        unused = [s for s in scenarios[cat] if s not in usage[cat]]
        if not unused: usage[cat], unused = [], list(scenarios[cat])
        scen = random.choice(unused)
        usage[cat].append(scen)

        itype = "Edge Case"
        if i in fin_indices:
            itype = int_pool[int_idx]
            int_idx += 1

        plan.append({"index": i, "category": cat, "scenario": scen, "interaction_type": itype, "persona_id": random.choice(personas)["id"]})
    return plan

def main():
    scenarios, personas = load_scenarios(), load_personas()
    p_map, client = {p["id"]: p for p in personas}, OpenAI(api_key=OPENAI_API_KEY)
    progress = load_progress()

    if "plan" not in progress:
        progress["plan"], progress["completed"] = build_generation_plan(scenarios, personas), 0
        save_progress(progress)

    plan, disk_count = progress["plan"], count_complete_records(OUTPUT_FILE)
    if disk_count < progress["completed"]:
        truncate_to_complete_records(OUTPUT_FILE, disk_count)
        progress["completed"] = disk_count
        save_progress(progress)

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for item in tqdm(plan[progress["completed"]:], initial=progress["completed"], total=TOTAL_SAMPLES):
            try:
                ex = generate_example(client, item["category"], item["scenario"], item["interaction_type"], p_map[item["persona_id"]])
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                f.flush()
                progress["completed"] += 1
                save_progress(progress)
            except Exception as e: print(f"\nError at {item['index']}: {e}")

if __name__ == "__main__": main()
