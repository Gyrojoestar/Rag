import json
from re import S
import time

import pandas as pd

from process.eval_filters import word_overlap
from google import genai
from pydantic import BaseModel

MODEL = "gemini-3.5-flash-lite"
client = genai.Client()
QUESTION_OVERLAP_LIMIT = 0.7  # starting guess, tune by reading examples
OUTPUT_PATH = "eval/generated_candidates.jsonl"
SECONDS_BETWEEN_CALLS = 4  # free tiers have rate limits

SINGLE_HOP_PROMPT = """You write test questions for a search system over annual reports.

Company: {company}
Text:
{chunk}

Write ONE question that can be answered using only the text above.
Rules:
- Name the company in the question. Never say "the report" or "this document".
- Do not copy phrases of more than 3 words from the text. Paraphrase.
- Ask about one specific fact, not a vague summary.
Reply with JSON only: {{"question": "...", "answer": "..."}}"""

COMPARISON_PROMPT = """You write test questions for a search system over annual reports.

Company A: {company_a}
Text A:
{chunk_a}

Company B: {company_b}
Text B:
{chunk_b}

Write ONE question that compares the two companies on a topic both texts cover.
Rules:
- Name both companies. Never say "the report" or "this document".
- The answer must need information from BOTH texts.
- Do not copy phrases of more than 3 words from either text.
Reply with JSON only: {{"question": "...", "answer": "..."}}"""

# ------ Gemini Output Schema ------
class QuestionAnswerList(BaseModel):
    question: list[str]
    answer: list[str]
    
    
def call_strong_llm(prompt: str) -> str:
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": QuestionAnswerList,
        }
    )
    return response.text
    

def parse_json_reply(reply_text):
    # Models sometimes wrap JSON in code fences, so strip them first
    cleaned_text = reply_text.strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if "question" not in parsed or "answer" not in parsed:
        return None
    return parsed


def save_candidate(candidate):
    # One line per question, so a crash halfway keeps everything done so far
    with open(OUTPUT_PATH, "a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(candidate) + "\n")


def generate_single_hop(csv_path):
    rows = pd.read_csv(csv_path)
    for index in range(len(rows)):
        company = rows["company"][index]
        chunk_text = rows["chunk_text"][index]

        reply = call_strong_llm(
            SINGLE_HOP_PROMPT.format(company=company, chunk=chunk_text)
        )
        parsed = parse_json_reply(reply)
        if parsed is None:
            continue  # bad JSON, skip
        if word_overlap(parsed["question"], chunk_text) > QUESTION_OVERLAP_LIMIT:
            continue  # copies the source wording, so it makes retrieval look too easy

        save_candidate(
            {
                "type": "single_hop",
                "question": parsed["question"],
                "reference_answer": parsed["answer"],
                "gold_chunk_ids": [int(rows["chunk_id"][index])],
                "gold_company": company,
                "gold_pages": [int(rows["page"][index])],
                "gold_texts": [chunk_text],
            }
        )
        time.sleep(SECONDS_BETWEEN_CALLS)
