# Qwen2-VL-2B Local Chatbot UI with Multi-Chat Sessions
# This script loads the Qwen/Qwen2-VL-2B-Instruct model and creates a
# conversational web interface using Gradio for multimodal chat,
# with support for multiple, separate, renamable, and deletable chat sessions.

# 1. Installation:
# Before running, make sure you have the necessary libraries installed.
# pip install --upgrade gradio torch transformers Pillow accelerate

import gradio as gr
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
import uuid

# --- Configuration ---
DEVICE = "auto"
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# --- Set Gradio Temp Directory ---
try:
    home_dir = os.path.expanduser("~")
    gradio_tmp_dir = os.path.join(home_dir, ".gradio_tmp")
    app_tmp_dir = os.path.join(gradio_tmp_dir, "qwen_vl_chatbot")
    os.makedirs(app_tmp_dir, exist_ok=True)
    os.environ['GRADIO_TEMP_DIR'] = app_tmp_dir
    print(f"Gradio temporary directory set to: {os.environ.get('GRADIO_TEMP_DIR')}")
except Exception as e:
    print(f"Could not set Gradio temporary directory: {e}")


# --- Model Loading ---
print(f"Loading model: {MODEL_ID}...")
try:
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map=DEVICE,
        trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()


# --- Chatbot & Session Management Functions ---

def create_new_session_state(name):
    """Creates a dictionary representing a new, empty chat session with a name."""
    return {"name": name, "history": [], "image": None}

def get_session_names(all_sessions_data):
    """Helper function to get an ordered list of session names."""
    return [s['name'] for s in all_sessions_data.values()]

def new_chat(all_sessions_data):
    """Creates a new chat session, adds it to the state, and makes it active."""
    session_id = str(uuid.uuid4())
    session_name = f"Chat {len(all_sessions_data) + 1}"
    all_sessions_data[session_id] = create_new_session_state(session_name)
    
    return all_sessions_data, session_id, gr.update(choices=get_session_names(all_sessions_data), value=session_name), gr.update(visible=True), gr.update(visible=True)

def switch_chat(session_name, all_sessions_data):
    """Switches the active chat session and reveals management buttons."""
    if not session_name:
        return None, [], None, gr.update(visible=False), gr.update(visible=False)
        
    active_session_id = None
    for sid, data in all_sessions_data.items():
        if data['name'] == session_name:
            active_session_id = sid
            break
    
    if active_session_id:
        active_session_data = all_sessions_data[active_session_id]
        return active_session_id, active_session_data['history'], active_session_data['image'], gr.update(visible=True), gr.update(visible=True)
    return None, [], None, gr.update(visible=False), gr.update(visible=False)

def show_rename_ui(session_name):
    """Makes the rename textbox and save button visible."""
    return gr.update(visible=True, value=session_name), gr.update(visible=True)

def save_chat_name(new_name, active_session_id, all_sessions_data):
    """Saves the new name for the active chat session and hides the rename UI."""
    if active_session_id and new_name.strip():
        all_sessions_data[active_session_id]['name'] = new_name.strip()
        new_choices = get_session_names(all_sessions_data)
        return all_sessions_data, gr.update(choices=new_choices, value=new_name.strip()), gr.update(visible=False), gr.update(visible=False)
    return all_sessions_data, gr.update(), gr.update(visible=False), gr.update(visible=False)

def delete_chat(active_session_id, all_sessions_data):
    """Deletes the currently active chat session."""
    if active_session_id in all_sessions_data:
        del all_sessions_data[active_session_id]

    new_choices = get_session_names(all_sessions_data)
    if not new_choices:
        # If no chats are left, create a new one manually.
        session_id = str(uuid.uuid4())
        session_name = "Chat 1"
        all_sessions_data[session_id] = create_new_session_state(session_name)
        new_choices = [session_name]
        
        # Construct the 9 return values
        return (
            all_sessions_data,
            session_id,
            gr.update(choices=new_choices, value=session_name),
            [],
            None,
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False)
        )
    else:
        # Otherwise, switch to the first remaining chat
        new_active_name = new_choices[0]
        # Find the new active session ID
        new_active_id = next(sid for sid, data in all_sessions_data.items() if data['name'] == new_active_name)
        
        active_session_data = all_sessions_data[new_active_id]
        history = active_session_data['history']
        image = active_session_data['image']

        # Construct the 9 return values
        return (
            all_sessions_data,
            new_active_id,
            gr.update(choices=new_choices, value=new_active_name),
            history,
            image,
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False)
        )


def add_text_message(text_prompt, all_sessions_data, active_session_id):
    if not active_session_id:
        all_sessions_data, active_session_id, _, _, _ = new_chat(all_sessions_data)
    history = all_sessions_data[active_session_id]['history']
    if text_prompt and text_prompt.strip():
        history.append([text_prompt, None])
    all_sessions_data[active_session_id]['history'] = history
    return all_sessions_data, history, ""

def handle_image_upload(image_input, all_sessions_data, active_session_id):
    if not active_session_id:
        all_sessions_data, active_session_id, _, _, _ = new_chat(all_sessions_data)
    history = all_sessions_data[active_session_id]['history']
    if image_input:
        all_sessions_data[active_session_id]['image'] = image_input
        history.append([None, "Image received. What would you like to know?"])
        all_sessions_data[active_session_id]['history'] = history
    return all_sessions_data, active_session_id, history

def generate_bot_response(all_sessions_data, active_session_id):
    if not active_session_id: return {} 
    active_session = all_sessions_data[active_session_id]
    history = active_session['history']
    image_state = active_session['image']
    if not history or (history[-1][0] is None and history[-1][1] is not None): return history
    print(f"--- Generating response for session {active_session_id} ---")
    messages = []
    if image_state: messages.append({"role": "user", "content": [{"type": "image"}]})
    for user_turn, bot_turn in history:
        if user_turn: messages.append({"role": "user", "content": [{"type": "text", "text": user_turn}]})
        if bot_turn and "Image received" not in bot_turn: messages.append({"role": "assistant", "content": [{"type": "text", "text": bot_turn}]})
    if messages and messages[-1]['role'] == 'assistant': messages.pop()
    try:
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images_to_process = [image_state] if image_state else None
        inputs = processor(text=[prompt], images=images_to_process, return_tensors="pt").to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        response = processor.batch_decode(generated_ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
        history[-1][1] = response
        all_sessions_data[active_session_id]['history'] = history
        print(f"Generated response: {response}")
    except Exception as e:
        print(f"Error during bot response generation: {e}")
        history[-1][1] = f"Error: {e}"
    return history


# --- Gradio Web UI ---
with gr.Blocks(theme=gr.themes.Soft(), css="#chatbot { min-height: 75vh; }") as demo:
    
    all_sessions = gr.State({})
    active_session_id = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1, min_width=200):
            gr.Markdown("### Chats")
            new_chat_btn = gr.Button("➕ New Chat")
            chat_selector = gr.Radio(label="Your Conversations", choices=[], interactive=True)
            
            with gr.Row():
                rename_btn = gr.Button("✏️ Rename", visible=False)
                delete_btn = gr.Button("🗑️ Delete", variant="stop", visible=False)

            rename_box = gr.Textbox(label="New Name", visible=False, interactive=True)
            save_rename_btn = gr.Button("Save Name", visible=False)

        with gr.Column(scale=4, variant="panel"):
            chatbot = gr.Chatbot(
                elem_id="chatbot",
                label="Qwen2-VL Chat",
                bubble_full_width=False,
                avatar_images=(None, "https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/resolve/main/qwen.png?download=true")
            )
            with gr.Row():
                image_box = gr.Image(type="pil", label="Upload Image", scale=1)
                text_box = gr.Textbox(scale=7, show_label=False, placeholder="Type your message here or upload an image...", container=False)
                submit_btn = gr.Button("Send", variant="primary", scale=1)

    # --- Event Listeners ---

    new_chat_btn.click(
        fn=new_chat,
        inputs=[all_sessions],
        outputs=[all_sessions, active_session_id, chat_selector, rename_btn, delete_btn]
    ).then(
        fn=lambda: ([], None, gr.update(visible=False), gr.update(visible=False)),
        outputs=[chatbot, image_box, rename_box, save_rename_btn]
    )

    chat_selector.select(
        fn=switch_chat,
        inputs=[chat_selector, all_sessions],
        outputs=[active_session_id, chatbot, image_box, rename_btn, delete_btn]
    )
    
    rename_btn.click(
        fn=show_rename_ui,
        inputs=[chat_selector],
        outputs=[rename_box, save_rename_btn]
    )

    save_rename_btn.click(
        fn=save_chat_name,
        inputs=[rename_box, active_session_id, all_sessions],
        outputs=[all_sessions, chat_selector, rename_box, save_rename_btn]
    )

    delete_btn.click(
        fn=delete_chat,
        inputs=[active_session_id, all_sessions],
        outputs=[all_sessions, active_session_id, chat_selector, chatbot, image_box, rename_btn, delete_btn, rename_box, save_rename_btn]
    )

    image_box.upload(
        fn=handle_image_upload,
        inputs=[image_box, all_sessions, active_session_id],
        outputs=[all_sessions, active_session_id, chatbot]
    )

    submit_btn.click(
        fn=add_text_message,
        inputs=[text_box, all_sessions, active_session_id],
        outputs=[all_sessions, chatbot, text_box]
    ).then(
        fn=generate_bot_response,
        inputs=[all_sessions, active_session_id],
        outputs=[chatbot]
    )
    
    text_box.submit(
        fn=add_text_message,
        inputs=[text_box, all_sessions, active_session_id],
        outputs=[all_sessions, chatbot, text_box]
    ).then(
        fn=generate_bot_response,
        inputs=[all_sessions, active_session_id],
        outputs=[chatbot]
    )

    def on_load(sessions_data):
        if not sessions_data:
            sessions_data, session_id, radio_update, _, _ = new_chat(sessions_data)
            return sessions_data, session_id, radio_update, gr.update(visible=True), gr.update(visible=True)
        
        first_session_name = get_session_names(sessions_data)[0]
        return sessions_data, list(sessions_data.keys())[0], gr.update(choices=get_session_names(sessions_data), value=first_session_name), gr.update(visible=True), gr.update(visible=True)

    demo.load(
        fn=on_load,
        inputs=[all_sessions],
        outputs=[all_sessions, active_session_id, chat_selector, rename_btn, delete_btn]
    )

if __name__ == "__main__":
    print("Launching Gradio UI...")
    demo.launch(share=False)
