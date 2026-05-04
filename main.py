# Import necessary libraries
import os
import json
import torch
import torch.nn as nn
import Levenshtein
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import CLIPVisionModel, CLIPProcessor
from accelerate import Accelerator
from tqdm.auto import tqdm
import pandas as pd

# Determine the device to use for training
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# --- Hyperparameters ---
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 512
MAX_ANSWER_LENGTH = 128
SAVE_PATH = "/Users/xavi/Developer/NBM/QA-ViT/checkpoints"

# --- File Paths ---
TRAIN_QA_PATH = "data/Textvqa_questions/TextVQA_0.5.1_train.json"
VAL_QA_PATH = "data/Textvqa_questions/TextVQA_0.5.1_val.json"
TRAIN_OCR_PATH = "data/Textvqa_questions/TextVQA_Rosetta_OCR_v0.2_train.json"
VAL_OCR_PATH = "data/Textvqa_questions/TextVQA_Rosetta_OCR_v0.2_val.json"
IMAGE_DIR = "data/train_images"

# Create save directory if it doesn't exist
os.makedirs(SAVE_PATH, exist_ok=True)

class TextVQADataset(Dataset):
    def __init__(self, qa_path, ocr_path, image_dir, tokenizer, clip_processor):
        with open(qa_path, 'r') as f:
            self.qa_data = json.load(f)['data']

        with open(ocr_path, 'r') as f:
            self.ocr_data = {item['image_id']: item for item in json.load(f)['data']}

        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.clip_processor = clip_processor
        self.box_token = "<box>"

        # Ensure the box token is in the tokenizer vocabulary
        if self.box_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens([self.box_token])

    def __len__(self):
        return len(self.qa_data)

    def __getitem__(self, idx):
        item = self.qa_data[idx]
        image_id = item['image_id']
        question = item['question']
        answers = item['answers']

        # Load image
        image_path = os.path.join(self.image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.clip_processor(images=image, return_tensors="pt").pixel_values.squeeze()

        # Get OCR info
        ocr_info = self.ocr_data.get(image_id, {})
        ocr_items = ocr_info.get("ocr_info", [])

        # Construct the structured prompt
        ocr_text_with_boxes = []
        for ocr_item in ocr_items:
            word = ocr_item["word"]
            bbox = ocr_item["bounding_box"]
            coords = [bbox['top_left_x'], bbox['top_left_y'],
                      bbox['top_left_x'] + bbox['width'], bbox['top_left_y'] + bbox['height']]
            ocr_text_with_boxes.append(f"{self.box_token} {coords[0]:.2f} {coords[1]:.2f} {coords[2]:.2f} {coords[3]:.2f} {word}")

        prompt = f"Question: {question}. OCR: {' '.join(ocr_text_with_boxes)}. Answer:"

        # Tokenize prompt
        input_ids = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt"
        ).input_ids.squeeze()

        # Tokenize and format the ground truth answer
        target_text = answers[0]
        labels = self.tokenizer(
            target_text,
            padding="max_length",
            truncation=True,
            max_length=MAX_ANSWER_LENGTH,
            return_tensors="pt"
        ).input_ids.squeeze()

        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "labels": labels,
            "image_id": image_id,
            "all_answers": answers
        }

from transformers.modeling_outputs import BaseModelOutput
class CrossAttentionVQAModel(nn.Module):
    def __init__(self, clip_vision_model, t5_model):
        super().__init__()
        self.clip = clip_vision_model
        self.t5 = t5_model

        # Freeze CLIP weights
        for param in self.clip.parameters():
            param.requires_grad = False

        # Projection layer for CLIP features
        self.visual_projection = nn.Linear(self.clip.config.hidden_size, self.t5.config.d_model)

        # Cross-attention fusion module
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=self.t5.config.d_model,
            num_heads=8,
            batch_first=True
        )

        self.ln1 = nn.LayerNorm(self.t5.config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.t5.config.d_model, 4 * self.t5.config.d_model),
            nn.GELU(),
            nn.Linear(4 * self.t5.config.d_model, self.t5.config.d_model)
        )
        self.ln2 = nn.LayerNorm(self.t5.config.d_model)

    def forward(self, pixel_values, input_ids, labels=None):
        with torch.no_grad():
            image_features = self.clip(pixel_values=pixel_values).last_hidden_state

        projected_image_features = self.visual_projection(image_features)

        text_embeddings = self.t5.encoder(input_ids=input_ids).last_hidden_state

        fused_features, _ = self.fusion_attention(
            query=text_embeddings,
            key=projected_image_features,
            value=projected_image_features
        )

        fused_features = self.ln1(fused_features + text_embeddings)
        fused_features = self.ln2(fused_features + self.ffn(fused_features))

        outputs = self.t5(
            input_ids=None,
            encoder_outputs=(fused_features,),
            labels=labels
        )

        return outputs

    def generate(self, pixel_values, input_ids, max_length):
        with torch.no_grad():
            image_features = self.clip(pixel_values=pixel_values).last_hidden_state
            projected_image_features = self.visual_projection(image_features)
            text_embeddings = self.t5.encoder(input_ids=input_ids).last_hidden_state

            fused_features, _ = self.fusion_attention(
                query=text_embeddings,
                key=projected_image_features,
                value=projected_image_features
            )

            fused_features = self.ln1(fused_features + text_embeddings)
            fused_features = self.ln2(fused_features + self.ffn(fused_features))

            
            encoder_outputs_with_fused_features = BaseModelOutput(last_hidden_state=fused_features)

            generated_ids = self.t5.generate(
                encoder_outputs=encoder_outputs_with_fused_features,
                max_length=max_length
            )
            return generated_ids

def calculate_anls_score(prediction, ground_truths, threshold=0.5):
    """
    Calculates the ANLS score for a single prediction against a list of ground truths.
    This version is based on the official TextVQA evaluation script.
    """
    prediction = str(prediction).lower().strip()
    ground_truths = [str(gt).lower().strip() for gt in ground_truths]

    if not ground_truths:
        return 0.0

    scores = []
    for gt in ground_truths:
        if gt == prediction:
            scores.append(1.0)
            continue

        distance = Levenshtein.distance(prediction, gt)
        length = max(len(prediction), len(gt))

        if length == 0:
            similarity = 1.0
        else:
            similarity = 1.0 - (distance / length)

        if similarity < threshold:
            scores.append(0.0)
        else:
            scores.append(similarity)

    return max(scores)

def main():
    # Initialize models and tokenizer
    t5_tokenizer = T5Tokenizer.from_pretrained("t5-base")
    # Add new token and resize embeddings
    t5_tokenizer.add_tokens(["<box>"])
    t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")
    t5_model.resize_token_embeddings(len(t5_tokenizer))

    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_vision_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")

    model = CrossAttentionVQAModel(clip_vision_model, t5_model)

    # Prepare datasets and dataloaders
    train_full_dataset = TextVQADataset(TRAIN_QA_PATH, TRAIN_OCR_PATH, IMAGE_DIR, t5_tokenizer, clip_processor)
    val_full_dataset = TextVQADataset(VAL_QA_PATH, VAL_OCR_PATH, IMAGE_DIR, t5_tokenizer, clip_processor)

    # --- Use a subset for a quick check ---
    subset_size_train = 34000  # Example: use 1000 training examples
    subset_size_val = 5000     # Example: use 200 validation examples

    train_dataset = torch.utils.data.Subset(train_full_dataset, range(subset_size_train))
    val_dataset = torch.utils.data.Subset(val_full_dataset, range(subset_size_val))

    def custom_collate_fn(batch):
      # Separate the different data types
      pixel_values = [item['pixel_values'] for item in batch]
      input_ids = [item['input_ids'] for item in batch]
      labels = [item['labels'] for item in batch]
      image_ids = [item['image_id'] for item in batch]
      all_answers = [item['all_answers'] for item in batch]

      # Stack the tensors to create a single tensor for each
      pixel_values = torch.stack(pixel_values)
      input_ids = torch.stack(input_ids)
      labels = torch.stack(labels)

      # Return the correctly batched data
      return {
          "pixel_values": pixel_values,
          "input_ids": input_ids,
          "labels": labels,
          "image_id": image_ids,
          "all_answers": all_answers  # This list of lists is kept as-is
      }

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Initialize accelerator
    accelerator = Accelerator()
    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )

    # --- Check for and load the latest checkpoint ---
    start_epoch = 0
    latest_checkpoint = None
    if os.path.exists(SAVE_PATH):
        # Find the latest checkpoint directory
        checkpoints = [d for d in os.listdir(SAVE_PATH) if d.startswith("checkpoint_epoch_")]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1]))
            print(f"Found latest checkpoint: {latest_checkpoint}. Loading state...")
            accelerator.load_state(os.path.join(SAVE_PATH, latest_checkpoint))
            start_epoch = int(latest_checkpoint.split('_')[-1])
            print(f"Resuming training from epoch {start_epoch+1}.")
    else:
        print("No checkpoints found. Starting training from scratch.")

    # --- Training Loop ---
    # New: Use start_epoch to continue from the last saved point
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
            outputs = model(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                labels=batch["labels"]
            )
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} - Training Loss: {avg_train_loss:.4f}")

        # --- Evaluation Loop with ANLS ---
        model.eval()
        predictions = []
        references = []
        anls_scores = []

        # New: Add a counter to limit the number of printed samples
        sample_print_count = 0
        max_samples_to_print = 0

        for batch in tqdm(val_loader, desc=f"Evaluation Epoch {epoch+1}"):
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values=batch["pixel_values"],
                    input_ids=batch["input_ids"],
                    max_length=MAX_ANSWER_LENGTH
                )

            decoded_preds = t5_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            # --- Corrected logic for printing samples ---
            input_ids_batch = batch["input_ids"]
            for i, (pred, ref_list) in enumerate(zip(decoded_preds, batch["all_answers"])):
                anls = calculate_anls_score(pred, ref_list)
                anls_scores.append(anls)
                is_exact_match = pred.lower().strip() in [r.lower().strip() for r in ref_list]

                if not is_exact_match and anls > 0.8 and sample_print_count < max_samples_to_print:
                    question_text = t5_tokenizer.decode(input_ids_batch[i], skip_special_tokens=True)

                    print("\n" + "="*50)
                    print(f"Sample #{sample_print_count+1} (Epoch {epoch+1})")
                    print(f"Question: {question_text}")
                    print(f"Ground Truth Answers: {ref_list}")
                    print(f"Model Prediction: {pred}")
                    print(f"Exact Match: {is_exact_match}")
                    print(f"ANLS Score: {anls:.4f}")
                    print("="*50 + "\n")
                    sample_print_count += 1

            predictions.extend(decoded_preds)
            references.extend(batch["all_answers"])

        if sample_print_count == 0:
            print(f"\nNo samples found where ANLS > 0.8 but Exact Match is False for Epoch {epoch+1}.\n")

        avg_anls = np.mean(anls_scores)

        correct_count = 0
        for pred, ref_list in zip(predictions, references):
            if pred.lower().strip() in [r.lower().strip() for r in ref_list]:
                correct_count += 1

        accuracy = correct_count / len(predictions)

        print(f"Epoch {epoch+1} - Validation Accuracy: {accuracy:.4f}")
        print(f"Epoch {epoch+1} - Validation Analysis: {avg_anls:.4f}")

        # --- Restored: Save the full state using Accelerator ---
        print(f"Saving checkpoint for epoch {epoch+1}...")
        accelerator.wait_for_everyone()
        accelerator.save_state(os.path.join(SAVE_PATH, f"checkpoint_epoch_{epoch+1}"))
        print("Checkpoint saved.")

if __name__ == '__main__':
    main()