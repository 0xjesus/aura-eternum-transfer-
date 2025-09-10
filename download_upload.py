#!/usr/bin/env python3
"""
Script to download a fine-tuned model from Together.ai and upload it to Hugging Face Hub
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from together import Together
from huggingface_hub import HfApi, create_repo, upload_folder
import shutil

# Load environment variables
load_dotenv()

# Configuration
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")
MODEL_NAME = os.getenv("MODEL_NAME")
JOB_ID = os.getenv("JOB_ID")

# Validate all required variables exist
if not all([TOGETHER_API_KEY, HF_TOKEN, HF_USERNAME, MODEL_NAME, JOB_ID]):
    print("❌ Error: Missing variables in .env file")
    print("Required: TOGETHER_API_KEY, HF_TOKEN, HF_USERNAME, MODEL_NAME, JOB_ID")
    sys.exit(1)

# Paths
DOWNLOAD_PATH = Path("./downloaded_model")
REPO_ID = f"{HF_USERNAME}/{MODEL_NAME}"

def download_from_together():
    """Download fine-tuned model from Together.ai"""
    print(f"📥 Downloading model with Job ID: {JOB_ID}")
    
    # Create download directory if it doesn't exist
    DOWNLOAD_PATH.mkdir(exist_ok=True)
    
    try:
        # Initialize Together client
        client = Together(api_key=TOGETHER_API_KEY)
        
        # Download the model
        client.fine_tuning.download(
            id=JOB_ID,
            output=str(DOWNLOAD_PATH)
        )
        
        print(f"✅ Model successfully downloaded to: {DOWNLOAD_PATH}")
        
        # List downloaded files
        print("\n📁 Downloaded files:")
        for file in DOWNLOAD_PATH.rglob("*"):
            if file.is_file():
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  - {file.relative_to(DOWNLOAD_PATH)} ({size_mb:.2f} MB)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        return False

def create_model_card():
    """Create README.md for the model repository"""
    readme_content = f"""---
license: apache-2.0
base_model: openai/gpt-oss-20b
tags:
- fine-tuned
- together-ai
- gpt-oss
- text-generation
language:
- en
widget:
- text: "Hello, my name is"
---

# {MODEL_NAME}

This model is a fine-tuned version of `openai/gpt-oss-20b` trained on Together.ai platform.

## Model Details

### Model Description
- **Developed by**: {HF_USERNAME}
- **Model type**: Causal Language Model
- **Language(s)**: English
- **License**: Apache 2.0
- **Fine-tuned from model**: openai/gpt-oss-20b

### Training Details
- **Training Platform**: Together.ai
- **Job ID**: {JOB_ID}
- **Base Model**: openai/gpt-oss-20b

## Uses

### Direct Use
This model can be used for text generation tasks, including:
- Creative writing
- Text completion
- Conversational AI
- Content generation

### Out-of-Scope Use
Users should avoid using this model for:
- Generating harmful or misleading content
- Making critical decisions without human oversight
- Applications requiring factual accuracy without verification

## How to Use

### Using Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("{REPO_ID}")
tokenizer = AutoTokenizer.from_pretrained("{REPO_ID}")

# Generate text
prompt = "Once upon a time"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs, 
    max_length=100,
    temperature=0.7,
    do_sample=True,
    top_p=0.9
)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)
```

### Using Together.ai API

```python
from together import Together

client = Together(api_key="YOUR_API_KEY")

response = client.chat.completions.create(
    model="{REPO_ID}",
    messages=[{{"role": "user", "content": "Hello! How are you?"}}],
)
print(response.choices[0].message.content)
```

## Limitations and Biases

- This model inherits the limitations and biases present in the base model (openai/gpt-oss-20b)
- The model's outputs should be carefully reviewed for accuracy and appropriateness
- Performance may vary depending on the specific use case

## Citation

If you use this model in your research, please cite:

```bibtex
@misc{{{MODEL_NAME.replace('-', '_')}_2024,
  author = {{{HF_USERNAME}}},
  title = {{{MODEL_NAME}}},
  year = {{2024}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{REPO_ID}}}}}
}}
```

## Contact

For questions or feedback about this model, please open an issue on the [model repository](https://huggingface.co/{REPO_ID}/discussions).
"""
    
    # Save README file
    readme_path = DOWNLOAD_PATH / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    
    print(f"✅ Model card created: {readme_path}")
    return readme_path

def upload_to_huggingface():
    """Upload model to Hugging Face Hub"""
    print(f"\n📤 Uploading to Hugging Face: {REPO_ID}")
    
    try:
        # Initialize Hugging Face API
        api = HfApi(token=HF_TOKEN)
        
        # Create repository (or get existing)
        try:
            create_repo(
                repo_id=REPO_ID,
                token=HF_TOKEN,
                private=False,
                exist_ok=True
            )
            print(f"✅ Repository ready: {REPO_ID}")
        except Exception as e:
            print(f"ℹ️  Repository might already exist: {e}")
        
        # Upload all files
        print("📦 Uploading files...")
        api.upload_folder(
            folder_path=str(DOWNLOAD_PATH),
            repo_id=REPO_ID,
            token=HF_TOKEN,
            commit_message=f"Upload fine-tuned model from Together.ai (Job ID: {JOB_ID})"
        )
        
        print(f"\n✅ Model successfully uploaded!")
        print(f"🔗 View your model at: https://huggingface.co/{REPO_ID}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error uploading to Hugging Face: {e}")
        return False

def cleanup():
    """Clean up downloaded files"""
    try:
        if DOWNLOAD_PATH.exists():
            shutil.rmtree(DOWNLOAD_PATH)
            print("🧹 Cleaned up temporary files")
    except Exception as e:
        print(f"⚠️  Warning: Could not clean up files: {e}")

def main():
    """Main execution flow"""
    print("=" * 50)
    print("🚀 Together.ai to Hugging Face Model Transfer")
    print("=" * 50)
    
    # Step 1: Download from Together.ai
    if not download_from_together():
        print("\n❌ Failed to download model. Exiting...")
        sys.exit(1)
    
    # Step 2: Create model card
    create_model_card()
    
    # Step 3: Upload to Hugging Face
    if not upload_to_huggingface():
        print("\n❌ Failed to upload model. Exiting...")
        sys.exit(1)
    
    # Step 4: Optional cleanup
    print("\n🤔 Do you want to delete the local files? (y/n): ", end="")
    if input().lower().strip() == 'y':
        cleanup()
    
    print("\n" + "=" * 50)
    print("✨ Process completed successfully!")
    print(f"🔗 Your model is available at: https://huggingface.co/{REPO_ID}")
    print("=" * 50)

if __name__ == "__main__":
    main()