import os
import json
import requests
from datetime import datetime

# ---------------------------------------
# 1. CONFIGURATION
# ---------------------------------------

API_KEY = os.getenv("GROQ_API_KEY")

MODEL = "openai/gpt-oss-120b"

API_URL = "https://api.groq.com/openai/v1/chat/completions"

CATEGORIES = [
    "Billing",
    "Technical",
    "Account",
    "Shipping"
]

# ---------------------------------------
# 2. FIVE TEST SUPPORT TICKETS
# ---------------------------------------

tickets = [
    {
        "id": 1,
        "text": "I was charged twice for the same order.",
        "expected": "Billing"
    },
    {
        "id": 2,
        "text": "My application crashes whenever I try to log in.",
        "expected": "Technical"
    },
    {
        "id": 3,
        "text": "I forgot my password and cannot access my account.",
        "expected": "Account"
    },
    {
        "id": 4,
        "text": "My package has not arrived even though delivery was expected yesterday.",
        "expected": "Shipping"
    },
    {
        "id": 5,
        "text": "The payment was deducted but my order still shows unpaid.",
        "expected": "Billing"
    }
]

# ---------------------------------------
# 3. FUNCTION TO CALL GROQ API
# ---------------------------------------

def ask_groq(prompt):

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0
    }

    response = requests.post(
        API_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------
# 4. ZERO-SHOT CLASSIFICATION
# ---------------------------------------

def zero_shot_classification(ticket):

    prompt = f"""
You are a customer support ticket classifier.

Classify the following ticket into exactly one category.

Categories:
Billing, Technical, Account, Shipping.

Return only the category name.

Ticket:
{ticket}
"""

    return ask_groq(prompt).strip()


# ---------------------------------------
# 5. FEW-SHOT CLASSIFICATION
# ---------------------------------------

def few_shot_classification(ticket):

    prompt = f"""
You are a customer support ticket classifier.

Classify the ticket using these examples.

Examples:

Ticket: I was charged twice for my purchase.
Category: Billing

Ticket: The application crashes when opened.
Category: Technical

Ticket: I cannot reset my password.
Category: Account

Ticket: My parcel has not been delivered.
Category: Shipping

Now classify this ticket.

Ticket: {ticket}

Return only one category:
Billing, Technical, Account, Shipping.
"""

    return ask_groq(prompt).strip()


# ---------------------------------------
# 6. JSON CLASSIFICATION
# ---------------------------------------

def json_classification(ticket):

    prompt = f"""
Classify the following customer support ticket.

Allowed categories:
Billing, Technical, Account, Shipping.

Return ONLY a valid JSON object in this format:

{{
    "category": "Billing"
}}

Ticket:
{ticket}
"""

    return ask_groq(prompt)


# ---------------------------------------
# 7. HELPER FUNCTIONS
# ---------------------------------------

def calculate_score(results):

    correct = sum(
        result["predicted"] == result["expected"]
        for result in results
    )

    return {
        "correct": correct,
        "total": len(results),
        "score": f"{correct}/{len(results)}"
    }


def clean_category(prediction):

    prediction = prediction.strip()

    for category in CATEGORIES:
        if prediction.lower() == category.lower():
            return category

    return prediction


# ---------------------------------------
# 8. MAIN PROGRAM
# ---------------------------------------

def main():

    if not API_KEY:
        print("ERROR: GROQ_API_KEY is not configured.")
        return

    output_lines = []

    results = {
        "model": MODEL,
        "date": datetime.now().isoformat(),
        "tickets": tickets,
        "zero_shot": [],
        "few_shot": [],
        "json_results": [],
        "scores": {}
    }

    def log(message=""):
        print(message)
        output_lines.append(str(message))

    log("=" * 60)
    log("DAY-02: SUPPORT TICKET CLASSIFIER")
    log("=" * 60)

    log(f"Model: {MODEL}")

    # -----------------------------------
    # DISPLAY TEST TICKETS
    # -----------------------------------

    log("\n1. FIVE TEST SUPPORT TICKETS")

    for ticket in tickets:

        log(
            f"\nTicket {ticket['id']}: "
            f"{ticket['text']}"
        )

        log(f"Expected Category: {ticket['expected']}")

    # -----------------------------------
    # ZERO-SHOT
    # -----------------------------------

    log("\n2. ZERO-SHOT CLASSIFICATION")

    for ticket in tickets:

        prediction = clean_category(
            zero_shot_classification(ticket["text"])
        )

        result = {
            "ticket_id": ticket["id"],
            "expected": ticket["expected"],
            "predicted": prediction,
            "correct": prediction == ticket["expected"]
        }

        results["zero_shot"].append(result)

        log(
            f"Ticket {ticket['id']} | "
            f"Expected: {ticket['expected']} | "
            f"Predicted: {prediction}"
        )

    zero_score = calculate_score(results["zero_shot"])

    log(f"Zero-shot Score: {zero_score['score']}")

    # -----------------------------------
    # FEW-SHOT
    # -----------------------------------

    log("\n3. FEW-SHOT CLASSIFICATION")

    for ticket in tickets:

        prediction = clean_category(
            few_shot_classification(ticket["text"])
        )

        result = {
            "ticket_id": ticket["id"],
            "expected": ticket["expected"],
            "predicted": prediction,
            "correct": prediction == ticket["expected"]
        }

        results["few_shot"].append(result)

        log(
            f"Ticket {ticket['id']} | "
            f"Expected: {ticket['expected']} | "
            f"Predicted: {prediction}"
        )

    few_score = calculate_score(results["few_shot"])

    log(f"Few-shot Score: {few_score['score']}")

    # -----------------------------------
    # JSON VALIDATION
    # -----------------------------------

    log("\n4. JSON CLASSIFICATION")

    valid_count = 0

    for ticket in tickets:

        raw_response = json_classification(ticket["text"])

        try:

            data = json.loads(raw_response)

            category = data.get("category")

            is_valid = (
                isinstance(category, str)
                and category in CATEGORIES
                and set(data.keys()) == {"category"}
            )

            if is_valid:
                valid_count += 1

            result = {
                "ticket_id": ticket["id"],
                "expected": ticket["expected"],
                "response": data,
                "valid_json": is_valid,
                "correct": (
                    category == ticket["expected"]
                    if is_valid else False
                )
            }

        except (json.JSONDecodeError, AttributeError):

            result = {
                "ticket_id": ticket["id"],
                "expected": ticket["expected"],
                "response": raw_response,
                "valid_json": False,
                "correct": False
            }

        results["json_results"].append(result)

        log(
            f"Ticket {ticket['id']} | "
            f"Response: {raw_response}"
        )

        log(f"Valid JSON: {result['valid_json']}")

    json_score = f"{valid_count}/5"

    # -----------------------------------
    # FINAL SCORES
    # -----------------------------------

    results["scores"] = {
        "zero_shot": zero_score,
        "few_shot": few_score,
        "valid_json": json_score
    }

    log("\n5. FINAL RESULTS")

    log(f"Zero-shot Score: {zero_score['score']}")
    log(f"Few-shot Score: {few_score['score']}")
    log(f"Valid JSON Responses: {json_score}")

    log("\nLimitation:")
    log(
        "Only five fictional support tickets were used. "
        "More real-world tickets are needed to evaluate "
        "general classification performance."
    )

    log("\n" + "=" * 60)
    log("PROGRAM EXECUTION COMPLETED")
    log("=" * 60)

    # -----------------------------------
    # SAVE TEXT OUTPUT
    # -----------------------------------

    with open(
        "output.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(output_lines))

    # -----------------------------------
    # SAVE JSON RESULTS
    # -----------------------------------

    with open(
        "results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nFiles generated successfully:")
    print("1. output.txt")
    print("2. results.json")


# ---------------------------------------
# 9. EXECUTE PROGRAM
# ---------------------------------------

if __name__ == "__main__":
    try:
        main()

    except requests.exceptions.RequestException as error:
        print("\nGroq API Error:", error)

    except Exception as error:
        print("\nUnexpected Error:", error)