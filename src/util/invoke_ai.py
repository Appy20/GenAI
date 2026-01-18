import google.generativeai as genai


def invoke_ai(system_message: str, user_message: str) -> str:
    """
    Generic function to invoke an AI model given a system and user message.
    Uses Google Gemini API. Set your API key via env variable $GOOGLE_API_KEY.
    """

    genai.configure()  # Automatically uses $GOOGLE_API_KEY environment variable
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=system_message,
    )
    response = model.generate_content(user_message)
    return response.text
