import pandas as pd
import json
import requests
import os
import re
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")


class FairPriceAgentWithGrok:
    def __init__(self, dataset_path, grok_api_url, api_key, model="llama-3.1-8b-instant"):
        self.df = pd.read_csv(dataset_path)
        self.grok_api_url = grok_api_url
        self.api_key = api_key
        self.model = model

    def suggest_price(self, product_name, category, brand, age_months, condition, location):
        subset = self.df[
            (self.df['category'].str.lower() == category.lower()) &
            (self.df['condition'].str.lower() == condition.lower())
        ]

        subset = subset[
            (subset['age_months'] >= age_months - 12) &
            (subset['age_months'] <= age_months + 12)
        ]

        if subset.empty:
            return {"message": "No similar products found in dataset."}

        min_price = int(subset['asking_price'].min())
        max_price = int(subset['asking_price'].max())
        avg_price = int(subset['asking_price'].mean())

        result = {
            "product_name": product_name,
            "brand": brand,
            "category": category,
            "condition": condition,
            "age_months": age_months,
            "location": location,
            "suggested_price_range": {
                "min_price": min_price,
                "avg_price": avg_price,
                "max_price": max_price
            },
            "reasoning": f"We compared {len(subset)} similar {condition.lower()} {category.lower()} items of {brand} in the dataset within ±12 months of age. "
                        f"Based on this, a fair range is {min_price}–{max_price} INR."
        }

        prompt = f"""
You are a negotiation assistant helping a customer buy a used product.

Product Details:
- Name: {product_name}
- Brand: {brand}
- Category: {category}
- Condition: {condition}
- Age: {age_months} months
- Location: {location}

Market Analysis:
- Price range: ₹{min_price:,} - ₹{max_price:,}
- Average price: ₹{avg_price:,}
- Based on {len(subset)} similar items

Create a negotiation strategy and buyer script. Return ONLY valid JSON in this format:
{{
    "negotiation_strategy": "Brief strategy tips for negotiating",
    "target_price": "Recommended target price",
    "customer_script": "Polite message template for contacting seller"
}}

Make the customer_script sound natural and professional.
            """

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a helpful negotiation assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3
        }

        resp = requests.post(self.grok_api_url, headers=headers, json=payload)
        resp_json = resp.json()

        if "choices" not in resp_json:
            result["grok_negotiate"] = f"Error: {resp_json}"
        else:
            content = resp_json["choices"][0]["message"]["content"].strip()
            try:
                negotiation = json.loads(content)
                result["grok_negotiate"] = negotiation
            except:
                result["grok_negotiate"] = content

        return result


# ==========================
# Chat Moderation Agent using LLM
# ==========================
class ChatModerationWithLLM:
    def __init__(self, grok_api_url, api_key, model="llama-3.1-8b-instant"):
        self.grok_api_url = grok_api_url
        self.api_key = api_key
        self.model = model

    def moderate_message(self, message):
        prompt = f"""
Analyze this message for inappropriate content and return a moderation decision.

Message: "{message}"

Check for:
- Abusive language or harassment
- Spam or promotional content
- Personal information (phone, email, address)
- Inappropriate requests

Return ONLY valid JSON in this format:
{{
    "status": "Safe|Flagged|Spam|Personal Info",
    "confidence": "High|Medium|Low",
    "reason": "Brief explanation of the decision"
}}
        """
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a moderation assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0
        }

        resp = requests.post(self.grok_api_url, headers=headers, json=payload)
        resp_json = resp.json()


        def parse_llm_json(content):
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "").strip()
            elif content.startswith("```"):
                content = content.replace("```", "").strip()
            try:
                return json.loads(content)
            except:
                return {"status": "Error", "reason": content}

        if "choices" in resp_json:
            content = resp_json["choices"][0]["message"]["content"].strip()
            return parse_llm_json(content)
        else:
            return {"status": "Error", "reason": resp_json}


if __name__ == "__main__":
    agent = FairPriceAgentWithGrok(
        dataset_path="dataset.csv",
        grok_api_url="https://api.groq.com/openai/v1/chat/completions",
        api_key=api_key
    )


    moderation_agent = ChatModerationWithLLM(
        grok_api_url='https://api.groq.com/openai/v1/chat/completions',
        api_key=api_key
    )


    print("\n--- Enter Product Details ---")
    product_name = input("Product Name: ")
    category = input("Category (Mobile/Laptop/Furniture/etc.): ")
    brand = input("Brand: ")
    age_months = int(input("Age in months: "))
    condition = input("Condition (Like New / Good / Fair): ")
    location = input("Location: ")

    # Get price suggestion + negotiation
    result = agent.suggest_price(product_name, category, brand, age_months, condition, location)
    print("\n--- Price Suggestion & Negotiation ---")
    print(json.dumps(result, indent=4))

    # Chat moderation 
    print("\n--- Chat Moderation (LLM) ---")
    while True:
        msg = input("\nEnter buyer message (or type 'exit' to quit): ")
        if msg.lower() == "exit":
            break
        moderation_result = moderation_agent.moderate_message(msg)
        print(json.dumps(moderation_result, indent=4))