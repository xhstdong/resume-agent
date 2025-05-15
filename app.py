import gradio as gr
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader, CSVLoader

"""
For more information on `huggingface_hub` Inference API support, please check the docs: https://huggingface.co/docs/huggingface_hub/v0.22.2/en/guides/inference
"""
client = InferenceClient("HuggingFaceH4/zephyr-7b-beta",
                         provider = 'hf-inference')

def respond(
    message,
    history: list[tuple[str, str]],
    system_message,
    max_tokens,
    temperature,
    top_p,
    file_obj,
):
    messages = [{"role": "system", "content": system_message}]

    # Process uploaded document (if provided)
    if file_obj:
        try:
            # Determine file type and load with appropriate loader
            if file_obj.name.endswith(".pdf"):
                loader = PyPDFLoader(file_obj.name)
            elif file_obj.name.endswith(".txt"):
                loader = TextLoader(file_obj.name)
            elif file_obj.name.endswith(".docx") or file_obj.name.endswith(".doc"):
                loader = UnstructuredWordDocumentLoader(file_obj.name)
            elif file_obj.name.endswith(".csv"):
                loader = CSVLoader(file_obj.name)
            else:
                raise ValueError("Unsupported file type.")

            documents = loader.load()
            context = "\n".join([doc.page_content for doc in documents])
            messages.append({"role": "user", "content": f"The following is the resume of a candidate: {context}"}) 
        except Exception as e:
            # Handle any errors during file processing
            raise ValueError(f"Error processing the document: {e}")
           
    for val in history:
        if val[0]:
            messages.append({"role": "user", "content": val[0]})
        if val[1]:
            messages.append({"role": "assistant", "content": val[1]})

    messages.append({"role": "user", "content": f"Based on the candidate's resume, and in a very concise manner, {message}" })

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
    
"""
For information on how to customize the ChatInterface, peruse the gradio docs: https://www.gradio.app/docs/chatinterface
"""
demo = gr.ChatInterface(
    # respond,
    fn = respond,
    additional_inputs=[
        gr.Textbox(value="You are an HR specialist reviewing resumes and providing feedback.", label="System message"),
        gr.Slider(minimum=1, maximum=2048, value=512, step=1, label="Max new tokens"),
        gr.Slider(minimum=0.1, maximum=4.0, value=0.7, step=0.1, label="Temperature"),
        gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=0.95,
            step=0.05,
            label="Top-p (nucleus sampling)",
        ),
        gr.File(label="Upload Resume", type="filepath")
    ],
)


if __name__ == "__main__":
    # demo.launch(share=True)
    demo.queue().launch()