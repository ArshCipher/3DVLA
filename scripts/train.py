import os
import argparse
import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.optim import AdamW
from tqdm import tqdm

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from models.vla_model import VLAModel
from data.vla_dataset import VLADataset
from utils.training_utils import get_linear_schedule_with_warmup, set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D-VLA Action Prediction (CALVIN debug)")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory containing processed dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for model checkpoints")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision training")
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    model_config = ModelConfig()
    training_config = TrainingConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        fp16=args.fp16
    )

    print(f"[INFO] Loading training data from: {os.path.join(args.data_root, 'training')}")
    print(f"[INFO] Loading validation data from: {os.path.join(args.data_root, 'validation')}")

    train_dataset = VLADataset(
        data_root=args.data_root,
        task_types=["action_prediction"],
        split="training"
    )
    eval_dataset = VLADataset(
        data_root=args.data_root,
        task_types=["action_prediction"],
        split="validation"
    )

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=True
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=True
    )

    model = VLAModel(model_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=training_config.warmup_steps,
        num_training_steps=len(train_dataloader) * training_config.num_epochs
    )
    scaler = torch.cuda.amp.GradScaler() if args.fp16 else None

    global_step = 0
    model.zero_grad()
    for epoch in range(training_config.num_epochs):
        epoch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch}", dynamic_ncols=True)
        model.train()
        for step, batch in enumerate(epoch_iterator):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if args.fp16:
                with torch.cuda.amp.autocast():
                    outputs = model(batch)
                    loss = outputs["losses"]["total_loss"]
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(batch)
                loss = outputs["losses"]["total_loss"]
                loss.backward()
                optimizer.step()
            
            scheduler.step()
            model.zero_grad()
            global_step += 1

            if global_step % 50 == 0:
                epoch_iterator.set_postfix(loss=loss.item(), refresh=True)  # Live loss update in the tqdm bar
                print(f"Step {global_step} | Loss: {loss.item():.4f}", flush=True)

        eval_loss = evaluate(model, eval_dataloader, device, args.fp16)
        print(f"Epoch {epoch} | Validation Loss: {eval_loss:.4f}", flush=True)
        save_model(model, optimizer, scheduler, global_step, epoch, args)

    save_model(model, optimizer, scheduler, global_step, training_config.num_epochs, args)

def evaluate(model, eval_dataloader, device, fp16):
    model.eval()
    total_loss = 0
    num_batches = 0
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="Evaluating", dynamic_ncols=True):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if fp16:
                with torch.cuda.amp.autocast():
                    outputs = model(batch)
            else:
                outputs = model(batch)
            total_loss += outputs["losses"]["total_loss"].item()
            num_batches += 1
    model.train()
    return total_loss / max(1, num_batches)

def save_model(model, optimizer, scheduler, global_step, epoch, args):
    checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_to_save = model.module if hasattr(model, "module") else model
    torch.save(model_to_save.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
    torch.save(optimizer.state_dict(), os.path.join(checkpoint_dir, "optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(checkpoint_dir, "scheduler.pt"))
    with open(os.path.join(checkpoint_dir, "training_args.txt"), "w") as f:
        f.write(str(args))
    print(f"[INFO] Model saved to {checkpoint_dir}", flush=True)

if __name__ == "__main__":
    main()
