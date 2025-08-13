from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the fine-tuned model and tokenizer
model_path = "./finetuned_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# Prepare a prompt
prompt = input("Enter your prompt: ")

# Encode the prompt
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# Generate text
# You can adjust parameters like max_length, num_return_sequences, do_sample, top_k, top_p
output = model.generate(
    input_ids,
    max_length=100,
    num_return_sequences=1,
    do_sample=True, # Set to True for more creative outputs
    top_k=50,
    top_p=0.95,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id # Use eos_token_id as pad_token_id
)

# Decode and print the generated text
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)