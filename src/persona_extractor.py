from litellm import completion

def extract_persona(template, retrieved_chunks):

    prompt = f"""
You are a persona extraction system for building a digital twin.

Using the template below, extract structured information.

TEMPLATE:
{template}

RULES:
- Follow TEMPLATE strictly
- Each field must be answered separately
- Do NOT invent facts
- If missing, write "Not mentioned"
- Return ONLY valid JSON

RETRIEVED DATA:
{retrieved_chunks}
"""

    response = completion(
        model="groq/llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response['choices'][0]['message']['content']