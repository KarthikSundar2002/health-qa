import pandas as pd
import spacy
from datasets import load_dataset

# Load English tokenizer for accurate sentence splitting
nlp = spacy.load("en_core_web_sm")

def prepare_medical_slicing_dataset():
    print("1. Loading MedQA Dataset...")
    # We use a subset or the full set. Using 'validation' for speed in this demo, 
    # switch to 'train' for the full project.
    dataset = load_dataset("GBaker/MedQA-USMLE-4-options", split="test") 
    
    processed_data = []

    print("2. Slicing Vignettes...")
    for row in dataset:
        full_text = row['question']
        
        # Use Spacy to split text into grammatical sentences
        doc = nlp(full_text)
        sentences = [sent.text.strip() for sent in doc.sents]
        
        # Filter: We need vignettes that are long enough (at least 3 sentences)
        # S1: Intro/Demographics
        # S2: The "Hidden" symptom we want the model to ask about
        if len(sentences) < 3:
            continue
            
        # --- THE SLICING LOGIC ---
        
        # INPUT: The user gives a vague opening (Sentence 1)
        user_input = sentences[0]
        
        # TARGET: The information the doctor needs next (Sentence 2)
        hidden_clue = sentences[1]
        
        # THINKING BLOCK: We construct a template-based thought
        # We pretend the model is analyzing the missing gap.
        thought_content = (
            f"Patient reports: '{user_input}'. "
            f"The immediate clinical context requires checking for associated symptoms or history. "
            f"I need to verify if the following is present: {hidden_clue}"
        )
        
        # RESPONSE: The model asks about the hidden clue
        # Since we are hacking this, we frame it as a verification question.
        final_response = f"Could you tell me if this is happening: {hidden_clue}?"
        
        # Format for the model
        # We use a custom XML tag structure for the training phase
        entry = {
            "instruction": f"You are a doctor. Interview this patient.\n\nPatient: {user_input}",
            "output": f"<think>{thought_content}</think>\n\n{final_response}"
        }
        
        processed_data.append(entry)

    # Convert to Pandas and Save
    df = pd.DataFrame(processed_data)
    print(f"3. Created {len(df)} training examples.")
    
    # Save as JSONL (Standard format for LLM training)
    df.to_json("med_active_inquiry.jsonl", orient="records", lines=True)
    print("Saved to 'med_active_inquiry.jsonl'")

    # Show a sample
    print("\n--- SAMPLE DATA ROW ---")
    print(df.iloc[0]['instruction'])
    print("--- RESPONSE ---")
    print(df.iloc[0]['output'])

if __name__ == "__main__":
    prepare_medical_slicing_dataset()