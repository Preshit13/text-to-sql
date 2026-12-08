"""Prompt format. The same one is used for the baseline, SFT, DPO and inference."""

SYSTEM = ("You are a text-to-SQL assistant. Given a SQLite database schema and a question, "
          "write one SQLite query that answers the question. Reply with the SQL only.")

END = "<|im_end|>"


def build_messages(question, schema, evidence=None):
    user = "Database schema:\n" + schema + "\n\n"
    if evidence:
        user += "Hint: " + evidence + "\n\n"
    user += "Question: " + question
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def build_prompt(tok, question, schema, evidence=None):
    """Chat-template text up to where the model starts writing SQL. Thinking is turned
    off so Qwen3 answers right away."""
    return tok.apply_chat_template(build_messages(question, schema, evidence), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def build_correction_prompt(tok, question, schema, evidence, bad_sql, error):
    """Self-correction prompt. The failed query goes in as the assistant turn and the error as a new user turn."""
    messages = build_messages(question, schema, evidence)
    messages.append({"role": "assistant", "content": bad_sql})
    messages.append({"role": "user", "content": "That query failed.\n" + error +
                     "\nWrite a corrected SQLite query. Reply with the SQL only."})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def extract_sql(text):
    """Strip code fences and any think block, keep only the first statement, on one line."""
    text = text.replace("```sql", "").replace("```", "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.split(";")[0]
    return " ".join(text.split())
