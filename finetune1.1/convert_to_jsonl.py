import json

with open(r'C:\Users\DELL\Desktop\PROJECTS\Rego_Agent\TEST_REPOS\TEST_12August\FineTuning\finetune1.1\synthetic_data_500.txt', 'r') as f:
    data = f.read()

conversations = data.strip().split('\n\n\n')

with open(r'C:\Users\DELL\Desktop\PROJECTS\Rego_Agent\TEST_REPOS\TEST_12August\FineTuning\finetune1.1\synthetic_data.jsonl', 'w') as f:
    for conv in conversations:
        if not conv.strip():
            continue
        parts = conv.strip().split('\n\nChatbot:\n')
        if len(parts) != 2:
            continue
        
        prompt = parts[0].replace('UserPrompt: "', '').strip().rstrip('"')
        completion = parts[1].strip()
        
        # Adding the instruction and output format for the model
        text = f'<s>[INST] {prompt} [/INST] {completion} </s>'
        json_record = json.dumps({'text': text})
        f.write(json_record + '\n')

print("Successfully converted data to JSONL format.")
