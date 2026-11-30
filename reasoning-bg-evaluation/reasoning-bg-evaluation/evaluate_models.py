import os
import torch
import time
import gc
import tempfile
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers import Kosmos2_5Config, AutoModel
from transformers import Kosmos2_5ForConditionalGeneration, AutoTokenizer

from huggingface_hub import snapshot_download
import evaluation_csv_file
import traceback
import sys
import argparse



def get_subject_areas(directory):
    """
    Reads file names from the specified directory and returns the Reasoning-BG
    text files (.txt), each holding a text, its questions and the answer key.
    
    Args:
        directory (str): Path to the directory containing the files
        
    Returns:
        list: List of file names
    """
    try:
        # Get list of files in the directory
        files = os.listdir(directory)
        
        # Filter files ending with '.txt'
        subject_areas = [file for file in files if file.endswith('.txt')]
        
        return sorted(subject_areas)  # Return sorted list for consistency
    except FileNotFoundError:
        print(f"Directory '{directory}' not found")
        return []
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        return []

def generate_prompt(text, test_csv_df, language):
    if language == 'en':
        prompt = "You will receive a text followed by a question with four answers. " + \
                "Only one of the answers (A, B, C, D) is correct. " + \
                "Chose the correct answer by its label, e.g., A. "\
                "Don't include anything else in your response. "\
                "Only the first 20 tokens of your response will be considered.\n"
        prompt += "Text:\n" + text + "\n"
        prompt += "The question is:\n" + evaluation_csv_file.format_questions_and_answers(test_csv_df, add_correct=False, only_one=True, language=language)
    else:
        prompt = "Ще получиш текст, последван от въпрос с четири отговора. " + \
                "Само един от отговорите (A, B, C, D) е верен. " + \
                "Посочи верния отговор чрез буквата преди него, например A. "\
                "Не включвай нищо друго в отговора. "\
                "Само първите 20 токъна от отговора ти ще бъдат разгледани.\n"
        prompt += "Текст:\n" + text + "\n"
        prompt += "Въпросът е:\n" + evaluation_csv_file.format_questions_and_answers(test_csv_df, add_correct=False, only_one=True, language=language)
    return prompt


def generate_response(area, model, tokenizer, parent_directory, language):
    # one file per text: text, questions and answer key
    test_csv = evaluation_csv_file.reasoning_bg_file(os.path.join(parent_directory, area))
    dfs = test_csv.get_split_dfs()

    start_time = time.time()
    response = []

    print(f"Model device: {model.device}")  # Prints the device of the model (e.g., 'cuda:0' or 'cpu')

    for df in dfs:
        prompt = generate_prompt(test_csv.text, df, language)
        print('Prompt: ' + prompt)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Add print statements to confirm the device
        print(f"Input tensors device: {inputs['input_ids'].device}")  # Prints the device of the input tensors

        # Generate response
        result = ''
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=True,            # sampling for variety
                temperature=0.7,           # randomness control
                top_p=0.9,                 # nucleus sampling
                pad_token_id=tokenizer.eos_token_id
            )
            result = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
            print(f"Model's response result: {result}")
        response.append(result)
    end_time = time.time()
        
    return start_time, end_time, list(map(lambda x: x.strip(), response)), test_csv


def evaluate_model(model_id, dest_dir, parent_directory, output_directory, areas, language):
    """
    Download, load, evaluate, and report on a single model.
    """

    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()

    print(f"\n=== Evaluating {model_id} ===")
    
    # Download to temp dir (ignores default HF cache)
    print("Downloading model...")
    local_dir = snapshot_download(
        repo_id=model_id,
        local_dir=dest_dir,
        local_dir_use_symlinks=False,  # Ensures full copy for cleanup
        resume_download=True  # Fresh download each time
    )
    
    # Load tokenizer and model (optimized for A100 CUDA)
    print("Loading model...")
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_quant_type="nf4",
        bnb_8bit_compute_dtype=torch.bfloat16,
        bnb_8bit_use_double_quant=True
    )

    model = None

    tokenizer = AutoTokenizer.from_pretrained(local_dir,
        use_fast=True,  # Use fast tokenizer for better performance
        trust_remote_code=True  # Allow custom code for non-standard models (if needed)
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Fix for some models

    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16, # For stability
        device_map="auto",          # Auto-offload to GPU via accelerate
        low_cpu_mem_usage=True,
        trust_remote_code=True  # Allow custom code for non-standard models
    )

    for area in areas:
        start_time, end_time, response, csv_file = generate_response(area, model, tokenizer, parent_directory, language)
        prefix_for_file_path = os.path.join(output_directory, model_id, area)
        evaluation_csv_file.write_utf8_file(prefix_for_file_path + '_response.txt', f"{response}")
        percentage_equal = csv_file.compare_results(response, model_id)
        compared = f"Correct: {csv_file.get_correct_results_from_self()}, Response: {response}"
        evaluation_csv_file.write_utf8_file(prefix_for_file_path + '_compared.txt', compared)
        evaluation_csv_file.write_utf8_file(prefix_for_file_path + '_percent.txt', str(percentage_equal))

        generation_time = end_time - start_time
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)  # Current VRAM usage in GB
    
        print(f"Response: {response}")
        print(f"Generation time: {generation_time:.2f} seconds")
        print(f"Peak VRAM usage: {vram_gb:.2f} GB")
    
    # Cleanup GPU memory
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    
    print("Evaluation complete. Cleaning up...")
    return generation_time, vram_gb

def print_results(output_directory, model_ids):
    print("\n=== Results ===")
    print("| Model ID | Texts | Questions | Correct | Accuracy (%) |")
    print("|----------|-------|-----------|---------|--------------|")
    for model_id in model_ids:
        correct, total, files = evaluation_csv_file.compare_output_files(os.path.join(output_directory, model_id), model_id)
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        print(f"| {model_id} | {files} | {total} | {correct} | {accuracy:.2f} |")


# Main automation loop
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate models on Reasoning-BG.")
    parser.add_argument('model_ids', nargs='+', help="Hugging Face model id(s)")
    parser.add_argument('--data', default='Reasoning-BG', help="folder with the Reasoning-BG .txt files")
    parser.add_argument('--output', default='outputs', help="folder for the model responses and scores")
    parser.add_argument('--models-dir', default='models', help="folder for downloaded models")
    parser.add_argument('--language', default='bg', choices=['bg', 'en'], help="language of the instruction")
    parser.add_argument('--results-only', action='store_true', help="only score the responses already in --output")
    args = parser.parse_args()

    parent_directory = args.data
    model_ids = args.model_ids

    if args.results_only:
        print_results(args.output, model_ids)
        sys.exit(0)

    areas = get_subject_areas(parent_directory)

    results = []
    for model_id in model_ids:
        try:
            dest_dir = os.path.join(args.models_dir, model_id)
            os.makedirs(dest_dir, exist_ok=True)
            time_taken, vram_used = evaluate_model(model_id, dest_dir, parent_directory, args.output, areas, args.language)
            results.append({
                "model_id": model_id,
                "time_s": time_taken,
                "vram_gb": vram_used,
                "model_dir_size_gb": sum(os.path.getsize(os.path.join(dest_dir, f)) for f in os.listdir(dest_dir) if os.path.isfile(os.path.join(dest_dir, f))) / (1024 ** 3) if os.path.exists(dest_dir) else 0
            })
        except Exception as e:
            stack_trace = traceback.format_exc()
            print(f"Error with {model_id}: {e}")
            print(f"Stack trace: {stack_trace}")
            results.append({"model_id": model_id, "error": str(e)})
    
    # Summary table
    print("\n=== Summary ===")
    print("| Model ID | Time (s) | VRAM (GB) | Notes |")
    print("|----------|----------|-----------|-------|")
    for res in results:
        notes = "Success" if "error" not in res else f"Error: {res['error']}"
        print(f"| {res['model_id']} | {res.get('time_s', 0.0):.2f} | {res.get('vram_gb', 0.0):.2f} | {notes} |")

    print_results(args.output, model_ids)
