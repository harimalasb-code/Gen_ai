
import llm
import json
import re

# 1. Select the Groq model
model = llm.get_model("groq/openai/gpt-oss-120b")

# 2. Define the support-ticket categories
categories = ["Billing", "Technical", "Account", "Shipping"]

# 3. Five fictional tickets with correct labels
tickets = [
    {
        "id": 1,
        "text": "I was charged twice for my monthly subscription.",
        "expected": "Billing"
    },
    {
        "id": 2,
        "text": "The application crashes whenever I click the login button.",
        "expected": "Technical"
    },
    {
        "id": 3,
        "text": "I forgot my password and cannot access my account.",
        "expected": "Account"
    },
    {
        "id": 4,
        "text": "My order has not arrived even though the delivery date has passed.",
        "expected": "Shipping"
    },
    {
        "id": 5,
        "text": "I want a refund because I was billed after cancelling my plan.",
        "expected": "Billing"
    }
]

# 4. ZERO-SHOT PROMPT
zero_shot_prompt = """
You are a support-ticket classifier.

Classify the ticket into exactly one of these categories:
Billing, Technical, Account, Shipping.

Return only the category name.
"""

# 5. FEW-SHOT PROMPT
few_shot_prompt = """
You are a support-ticket classifier.

Classify each ticket into exactly one category:
Billing, Technical, Account, Shipping.

Examples:
Ticket: I paid twice for one order.
Category: Billing

Ticket: My application shows an error when opening.
Category: Technical

Ticket: I cannot reset my account password.
Category: Account

Ticket: My parcel is delayed.
Category: Shipping

Return only the category name.
"""

# 6. Function to classify a ticket
def classify(ticket, prompt):
    response = model.prompt(
        ticket,
        system=prompt
    )
    return response.text().strip()


# 7. Extract category from model response
def extract_category(response):
    text = response.lower()

    for category in categories:
        if re.search(r"\b" + category.lower() + r"\b", text):
            return category

    return "Invalid"


# 8. Calculate routing accuracy
def calculate_score(results):
    correct = 0

    for result in results:
        if result["predicted"] == result["expected"]:
            correct += 1

    return correct


# 9. Run ZERO-SHOT and FEW-SHOT tests
zero_results = []
few_results = []

print("\n========== ZERO-SHOT RESULTS ==========")

for ticket in tickets:
    answer = classify(ticket["text"], zero_shot_prompt)
    predicted = extract_category(answer)

    zero_results.append({
        "id": ticket["id"],
        "expected": ticket["expected"],
        "predicted": predicted
    })

    print(f"\nTicket {ticket['id']}")
    print("Expected:", ticket["expected"])
    print("Predicted:", predicted)


print("\n========== FEW-SHOT RESULTS ==========")

for ticket in tickets:
    answer = classify(ticket["text"], few_shot_prompt)
    predicted = extract_category(answer)

    few_results.append({
        "id": ticket["id"],
        "expected": ticket["expected"],
        "predicted": predicted
    })

    print(f"\nTicket {ticket['id']}")
    print("Expected:", ticket["expected"])
    print("Predicted:", predicted)


# 10. Calculate both routing scores
zero_score = calculate_score(zero_results)
few_score = calculate_score(few_results)

print("\n========== ROUTING SCORES ==========")
print("Zero-shot score:", zero_score, "/ 5")
print("Few-shot score:", few_score, "/ 5")


# 11. JSON TEMPLATE PROMPT
json_prompt = """
You are a support-ticket classifier.

Classify the ticket into exactly one category:
Billing, Technical, Account, Shipping.

Return only a valid JSON object in this format:

{
    "category": "Billing",
    "reason": "Short explanation"
}

Do not include Markdown or any text outside the JSON object.
"""


# 12. Run all five tickets and check JSON validity
valid_json_count = 0

print("\n========== JSON RESULTS ==========")

for ticket in tickets:
    response = classify(ticket["text"], json_prompt)

    print(f"\nTicket {ticket['id']}")
    print("Response:", response)

    try:
        # Extract JSON even if the model adds extra text
        match = re.search(r"\{.*\}", response, re.DOTALL)

        if not match:
            raise ValueError("JSON object not found")

        data = json.loads(match.group())

        if (
            isinstance(data, dict)
            and data.get("category") in categories
            and isinstance(data.get("reason"), str)
        ):
            valid_json_count += 1
            print("Valid JSON: Yes")
        else:
            print("Valid JSON: No")

    except (json.JSONDecodeError, ValueError):
        print("Valid JSON: No")


# 13. Final JSON score
print("\n========== FINAL SUMMARY ==========")
print("Zero-shot routing:", zero_score, "/ 5")
print("Few-shot routing:", few_score, "/ 5")
print("Valid JSON responses:", valid_json_count, "/ 5")
