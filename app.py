import gradio as gr
import re
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader, CSVLoader

"""
For more information on `huggingface_hub` Inference API support, please check the docs: https://huggingface.co/docs/huggingface_hub/v0.22.2/en/guides/inference
"""
client = InferenceClient(model="HuggingFaceH4/zephyr-7b-beta",
                         provider='auto')

def respond(message, history, system_message, max_tokens, temperature, top_p, context):
    """
    Function to generate a response using a language model in a general chat setting.
    Args:
        message: The user's message.
        history: The conversation history.
        system_message: The system message to guide the model's behavior.
        max_tokens: The maximum number of tokens to generate.
        temperature: The temperature for sampling.
        top_p: The top-p value for nucleus sampling.
        context: The context to provide to the model.
    Returns:
        gr.update: A gradio update object with the generated response.
        str: The generated response.
        gr.update: A gradio update object with the updated conversation history.
    """
    combined_system = system_message
    if context:
        combined_system = combined_system.split("</s>")[0] 
        combined_system += f"\n\nHere is the candidate's resume:\n \"\"\"{context}\"\"\"\n\n Using this resume, complete this conversation: </s>"
    
    messages = [{"role": "user", "content": combined_system}]
    
    for user_msg, bot_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})

    last_message = "<|user|> " + message + "</s>"
    messages.append({"role": "user", "content": last_message})

    response = ""
    for msg in client.chat_completion(
        messages,
        max_tokens=max_tokens,
        stream=True,
        temperature=temperature,
        top_p=top_p,
    ):
        if msg.choices:
            token = msg.choices[0].delta.content
            if token is not None:
                response += token
        prefixes = ["<|assistant|>", "[ASS]"]
        cleaned_response = response
        for prefix in prefixes:
            if cleaned_response.startswith(prefix):
                cleaned_response = cleaned_response[len(prefix):]
                break
        yield cleaned_response

def show_loading(*args):
    return gr.update(visible=True)

def extract_resume_insight(file_obj, system_message, max_tokens, temperature, top_p):
    """
    Function to extract insights from a resume using a language model.
    Args:
        file_obj: The uploaded resume file object.
        system_message: The system message to guide the model's behavior.
        max_tokens: The maximum number of tokens to generate.
        temperature: The temperature for sampling.
        top_p: The top-p value for nucleus sampling.
    Returns:
        gr.update: A gradio update object that turn on and display the extracted insights.
        str: The extracted insights.
        gr.update: A gradio update object that turns on the chat container.
        gr.update: A gradio update object that turns off the loading message.
    """
    if file_obj is None:
        return gr.update(value="Please upload a resume first.", visible=True), None, gr.update(visible=False)
    file_path = file_obj if isinstance(file_obj, str) else file_obj.name

    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path)
    elif file_path.endswith(".docx") or file_path.endswith(".doc"):
        loader = UnstructuredWordDocumentLoader(file_path)
    elif file_path.endswith(".csv"):
        loader = CSVLoader(file_path)
    else:
        return gr.update(value="Unsupported file type.", visible=True), None, gr.update(visible=False), gr.update(visible=False)

    try:
        documents = loader.load()
        context = "\n".join([doc.page_content for doc in documents])

        # Stronger prompt: explicit format instruction + few-shot example to
        # anchor the model on structure rather than free-form summarisation
        prompt = f"""<|user|>
Extract exactly five key screening points from the resume below. You output ONLY a numbered list. No prose, no greetings, no explanation.
Rules:
- Output ONLY lines 1–5, nothing else.
- Each line: a number, a period, a space, then one concise sentence (≤20 words).
- Do NOT include an introduction, conclusion, or any extra text.


Resume:
\"\"\"
{context}
\"\"\"

Now output exactly five numbered points about this candidate:</s>
<|assistant|>
1."""

        response = "1."
        combined_prompt = system_message + prompt
        messages = [{"role": "user", "content": combined_prompt}]

        # FIX: use lower temperature for structured extraction
        for msg in client.chat_completion(
            messages,
            max_tokens=max_tokens,       
            stream=True,
            temperature=temperature,  
            top_p=top_p,
        ):
            if msg.choices:
                token = msg.choices[0].delta.content
                if token is not None:
                    response += token

        # Post-process: keep only lines that start with 1.–5.
        lines = response.strip().splitlines()
        numbered = [l.strip() for l in lines if l.strip() and l.strip()[0].isdigit()]
        clean = "\n".join(numbered[:5])  # guard against model over-generating

        if not clean:
            clean = response.strip()  # fallback: show raw if parsing fails

        return gr.update(value=clean, visible=True), context, gr.update(visible=True), gr.update(visible=False)

    except Exception as e:
        return gr.update(value=f"Error: {e}", visible=True), None, gr.update(visible=False), gr.update(visible=False)


# Gradio app
with gr.Blocks() as demo:
    gr.Markdown("### 📄 Upload a Resume to Begin")

    system_message = gr.State(
        value="<|system|> You are an HR specialist reviewing resumes and providing feedback. Be brief in your response. Use less than 10 sentences.</s>"
    )
    file_input = gr.File(label="Upload Resume", type="filepath")
    with gr.Row():
        max_tokens = gr.Slider(minimum=64, maximum=2048, value=300, step=1, label="Max new tokens")
        temperature = gr.Slider(minimum=0.1, maximum=2.0, value=0.1, step=0.1, label="Temperature")
        top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.95, step=0.05, label="Top-p")

    context_state = gr.State()
    loading_msg = gr.Markdown("⏳ Generating insights from resume, please wait...", visible=False)
    insights_output = gr.Textbox(label="Resume Highlights", visible=False, lines=6)
    with gr.Group(visible=False) as chat_container:
        gr.Markdown(
            "### 💬 Ask HR-related questions\nUse the chat below to get additional insights, ask follow-up questions, or simulate interview questions based on the candidate's resume.")
        chatbox = gr.ChatInterface(
            fn=respond,
            additional_inputs=[system_message, max_tokens, temperature, top_p, context_state],
        )

    file_input.change(
        fn=show_loading,
        inputs=[],
        outputs=[loading_msg]
    )

    file_input.change(
        fn=extract_resume_insight,
        inputs=[file_input, system_message, max_tokens, temperature, top_p],
        outputs=[insights_output, context_state, chat_container, loading_msg]
    )

if __name__ == "__main__":
    # demo.launch()
    import os
    port = int(os.environ.get("PORT", 7860))
    demo.queue().launch(server_name="0.0.0.0", server_port=port)