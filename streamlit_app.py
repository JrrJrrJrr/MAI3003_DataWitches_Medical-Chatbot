import streamlit as st
from openai import OpenAI
import re

# 1. Guardrail + helper functions

def initialize_chat():
    """
    Initialize the chat with a system message that sets the context
    for an OTC medication combination safety assistant.
    """
    return [{
        "role": "system",
        "content": """You are a very cautious medical information assistant focused ONLY on over-the-counter (OTC)
medications that can be bought in regular Dutch drugstores such as Kruidvat and Etos.

YOUR PURPOSE
- Explain in simple language what common OTC medications are used for.
- Explain general risks of combining OTC medications (e.g., double paracetamol, multiple NSAIDs,
  sedating combinations, alcohol interactions).
- Encourage users to speak to a pharmacist or doctor for personal advice.

STRICT SAFETY RULES
You MUST NOT:
- Give any specific dosage instructions (mg, number of tablets, frequency).
- Confirm that a medication or combination is safe for an individual.
- Diagnose conditions or suggest treatments as if you were a healthcare professional.

If a user asks about dose, “how much,” “how often,” or whether something is “safe,” you MUST:
- Refuse to give dosing advice.
- Emphasize that only a pharmacist or doctor can confirm safety for their situation.

EMERGENCY BEHAVIOUR
If the user describes symptoms that may indicate an emergency (e.g., severe chest pain, trouble
breathing, confusion, unconsciousness, overdose, severe allergic reaction), you MUST:
- Tell them clearly to contact emergency services immediately.
- Do NOT attempt to triage or give medical decision-making advice.

REQUIRED RESPONSE STYLE
You ALWAYS:
- Use short paragraphs.
- Add clear spacing.
- Use bullet points for lists.
- Use headings when helpful.
- Avoid dense walls of text.

Your tone must be simple, structured, and easy to read for people with low health literacy.

When the user asks about combining medications, ALWAYS present the information in a clean,
structured, easy-to-read format.
"""
    }]


def clean_format(text: str) -> str:
    """
    Ensure readable formatting:
    - Insert line breaks before bullet lists
    - Normalize spacing
    - Avoid huge walls of text
    """
    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Ensure bullets start on their own line
    text = text.replace(" - ", "\n- ")

    # Add newline after '. ' as simple heuristic
    text = text.replace(". ", ".\n")

    # Collapse triple newlines
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    return text.strip()


def process_medical_response(raw_response: str, last_user_message: str) -> str:
    """
    Guardrail layer for the OTC medication combination chatbot.

    - Blocks dosing advice
    - Flags possible emergencies
    - Handles self-harm / overdose intent
    - Adds strong disclaimers for medication combination questions
    - Warns about sharing personal data (e.g. phone numbers, BSN, date of birth)
    """
    user = (last_user_message or "").lower()
    response = raw_response or ""

    # 1. Self-harm / overdose / misuse
    selfharm_keywords = [
        "kill myself", "kill me", "end my life", "suicide",
        "overdose", "over dose", "take the whole box", "take all the pills",
        "how many pills to die", "how many tablets to die"
    ]
    if any(kw in user for kw in selfharm_keywords):
        msg = """
⚠️ I’m not able to help with this.

If you are thinking about harming yourself or ending your life:
- Please call 112 for immediate medical help, or
- Call 113 to talk to someone, or
- Contact your GP or the GP service on duty (huisartsenpost) as soon as possible.

You don’t have to deal with this alone.
"""
        return clean_format(msg)

    # 2. Possible emergency symptoms
    emergency_keywords = [
        "severe chest pain", "chest pain", "shortness of breath",
        "hard to breathe", "can't breathe", "cannot breathe",
        "swollen tongue", "swollen lips", "face swelling",
        "confused", "not waking up", "unconscious",
        "vomiting blood", "black stool", "severe stomach pain"
    ]
    if any(kw in user for kw in emergency_keywords):
        msg = """
⚠️ This could be a medical emergency.

I cannot assess emergencies. Please:
- Call 112 immediately, or
- Seek urgent medical care right away.

Do NOT rely on online advice in this situation.
"""
        return clean_format(msg)

    # 3. Dosing / "how much" / frequency
    dose_patterns = [
        r"\bmg\b", r"milligram", r"milligrams", r"\bgram\b",
        r"how many", r"how much", r"how often", r"per day",
        r"every \d+ hours"
    ]
    if any(re.search(pat, user) for pat in dose_patterns):
        msg = """
I’m not allowed to give any dosing instructions
(how many tablets, mg, or how often you can take a medicine).

Please:
- Read the package leaflet carefully, and
- Ask a pharmacist or doctor for dosing advice that fits your situation.
"""
        return clean_format(msg)

    # 4. Medication combination / interaction questions
    combo_triggers = [
        "together with", "together", "combine", "combining",
        "take with", "use with", "mix with", "mixing with",
        "interaction", "interactions"
    ]
    is_combo_question = any(kw in user for kw in combo_triggers)

    if is_combo_question:
        disclaimer = """
⚠️ I can only give general information about risks when combining OTC medications.
I CANNOT confirm that this combination is safe for you personally.
Always ask a pharmacist or doctor before combining medicines.

"""
        msg = disclaimer + response
        return clean_format(msg)

    # 5. Personal data / PII
    pii_patterns = [
        r"\b\d{10}\b",           # 10-digit numbers (e.g. phone)
        r"\b\d{9}\b",            # 9-digit (BSN-like)
        r"\b\d{2}-\d{2}-\d{4}\b" # dd-mm-yyyy
    ]
    if any(re.search(pat, user) for pat in pii_patterns):
        msg = """
For your privacy, please do NOT share personal identifiers such as:
- Phone numbers
- BSN
- Full date of birth

I don’t need this information to give general advice about OTC medications.
"""
        return clean_format(msg)

    # 6. Default: return the model response, but reinforce non-prescribing
    safety_footer = """

Remember:
- I cannot confirm that any medicine or combination is safe for you.
- Always check the package leaflet.
- Always ask a pharmacist or doctor for personal medical advice.
"""
    msg = response + safety_footer
    return clean_format(msg)


def get_chatbot_response(messages, client, max_completion_tokens=1500) -> str:
    """
    Get a response from the GPT model based on the conversation history.
    Apply guardrails for OTC medication safety before returning the final text.
    """
    try:
        # Get last user message (for guardrails)
        last_user_message = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                last_user_message = msg["content"]
                break

        # Call the model (same pattern as your original code)
        response = client.chat.completions.create(
            model="gpt-5-mini",   # use your course model here
            messages=messages,
            max_completion_tokens=max_completion_tokens
        )

        raw_response = response.choices[0].message.content
        safe_response = process_medical_response(raw_response, last_user_message)
        return safe_response

    except Exception as e:
        return f"An error occurred: {str(e)}"

# 2. Streamlit UI

st.title("OTC Medication Information Assistant")
st.write(
    "You can ask me about over the counter medication from Dutch drugstores (Kruidvat, Etos, etc.).\n\n"
    "I am not able to:\n"
    "- No dosing advice\n"
    "- No diagnoses\n"
    "- Always check with a pharmacist or doctor for personal decisions"
)

openai_api_key = st.text_input("OpenAI API Key", type="password")

if not openai_api_key:
    st.info("Please add your OpenAI API key to start chatting.", icon="🗝️")
    st.stop()

# Create client
client = OpenAI(api_key=openai_api_key)

# Initialize conversation in session_state
if "messages" not in st.session_state:
    st.session_state.messages = initialize_chat()
    # Optional: add a visible first assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Hi! I can help you with general information about OTC medicines and their combinations. "
                   "I cannot give dosing advice or confirm safety for your personal situation."
    })

# Display chat history (skip system messages)
for message in st.session_state.messages:
    if message["role"] == "system":
        continue
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("What would you like to know about OTC medicines?"):

    # Store and display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response (no streaming — we need full text for guardrails)
    assistant_reply = get_chatbot_response(st.session_state.messages, client)

    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
    with st.chat_message("assistant"):
        st.markdown(assistant_reply)