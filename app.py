import gradio as gr
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader, CSVLoader

"""
For more information on `huggingface_hub` Inference API support, please check the docs: https://huggingface.co/docs/huggingface_hub/v0.22.2/en/guides/inference
"""
client = InferenceClient("HuggingFaceH4/zephyr-7b-beta",
                         provider = 'hf-inference')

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
    messages = [{"role": "system", "content": system_message}]
    
    # Use resume as context
    if context:
        messages.append({"role": "user", "content": f"The following is the candidate's resume:\n{context}"})

    # Add the conversation history to improve chat quality
    for user_msg, bot_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})

    messages.append({"role": "user", "content": message})

    response = ""
    for message in client.chat_completion(
        messages,
        max_tokens=max_tokens,
        stream=True,
        temperature=temperature,
        top_p=top_p,
    ):
        token = message.choices[0].delta.content
        response += token
        yield response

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
    # prompt for file upload
    if file_obj is None:
        return gr.update(value="Please upload a resume first.", visible=True), None, gr.update(visible=False)
    file_path = file_obj if isinstance(file_obj, str) else file_obj.name
    # Determine file type and load with appropriate loader
    if file_path.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path.name)
    elif file_path.name.endswith(".txt"):
        loader = TextLoader(file_path.name)
    elif file_path.name.endswith(".docx") or file_path.name.endswith(".doc"):
        loader = UnstructuredWordDocumentLoader(file_path.name)
    elif file_path.name.endswith(".csv"):
        loader = CSVLoader(file_path.name)
    else:
        return gr.update(value="Unsupported file type.", visible=True), None, gr.update(visible=False)

    # Extract text from the document
    try: 
        documents = loader.load()
        context = "\n".join([doc.page_content for doc in documents])

        prompt = f"""
            You are an experienced HR professional evaluating resumes.

            Your task is to extract **exactly five** key points from the candidate's resume that are most important for HR screening.

            Be **brief** and use the following format (no more, no less):

            1. [First point]
            2. [Second point]
            3. [Third point]
            4. [Fourth point]
            5. [Fifth point]

            Resume:
            \"\"\"
            {context}
            \"\"\"
            """
        response = ""
        messages = [{"role": "system", "content": system_message}, {"role": "user", "content": prompt}]

        for message in client.chat_completion(
            messages,
            max_tokens=max_tokens,
            stream=True,
            temperature=temperature,
            top_p=top_p,
        ):
            token = message.choices[0].delta.content

            response += token
        
        return gr.update(value=response, visible=True), context, gr.update(visible=True), gr.update(visible=False)
    except Exception as e:
        return gr.update(value=f"Error: {e}", visible=True), None, gr.update(visible=False), gr.update(visible=False)  
    
# Gradio app
with gr.Blocks() as demo:
    # require a resume to be uploaded by user
    gr.Markdown("### 📄 Upload a Resume to Begin")
    
    system_message = gr.State(
    value="You are an HR specialist reviewing resumes and providing feedback."
    )
    file_input = gr.File(label="Upload Resume", type="filepath")
    with gr.Row():
        max_tokens = gr.Slider(minimum=64, maximum=2048, value=512, step=1, label="Max new tokens")
        temperature = gr.Slider(minimum=0.1, maximum=2.0, value=0.7, step=0.1, label="Temperature")
        top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.95, step=0.05, label="Top-p")

    # Use state to change UI flow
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

    # Trigger when file is uploaded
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
    # demo.launch(share=True)
    demo.queue().launch()