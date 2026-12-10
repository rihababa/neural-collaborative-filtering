"""Generic training and validation loop for GMF, MLP, and NeuMF."""
import copy
import torch
import torch.nn as nn
import numpy as np

# Import your class
from src.data.negative_sampling import NegativeSampler 
from src.evaluation import evaluate_model

def train_epoch(model, train_df, sampler, optimizer, device, batch_size=1024):
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss, total_samples = 0.0, 0

    # Convert DataFrame to numpy arrays for faster slicing
    users_arr = train_df["user_idx"].to_numpy()
    items_arr = train_df["item_idx"].to_numpy()
    
    # Shuffle indices
    indices = np.arange(len(users_arr))
    np.random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        
        batch_users = users_arr[batch_idx]
        batch_pos = items_arr[batch_idx]
        
        # Use your NegativeSampler class to get negatives for this batch
        users_t, pos_t, neg_t = sampler.sample(batch_users, batch_pos)
        
        users_t = users_t.to(device)
        pos_t = pos_t.to(device)
        neg_t = neg_t.to(device)

        pos_logits = model(users_t, pos_t)
        neg_logits = model(users_t, neg_t)

        pos_loss = criterion(pos_logits, torch.ones_like(pos_logits))
        neg_loss = criterion(neg_logits, torch.zeros_like(neg_logits))
        loss = pos_loss + neg_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * users_t.size(0)
        total_samples += users_t.size(0)

    return total_loss / total_samples


def train_and_validate(model, train_df, val_df, n_items, user_positives, 
                       device, epochs=20, batch_size=1024, num_neg=4, lr=1e-3):
    """Trains model and tracks the best version based on Validation HR@10."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Initialize your custom sampler
    sampler = NegativeSampler(n_items, user_positives, num_neg=num_neg)
    
    best_state = None
    best_val_hr10 = -1.0

    for epoch in range(1, epochs + 1):
        # Pass the sampler into train_epoch
        train_loss = train_epoch(model, train_df, sampler, optimizer, device, batch_size)

        # Validate
        val_metrics = evaluate_model(model, val_df, train_df, n_items, 
                                     k_list=(10,), device=device)
        val_hr10 = val_metrics["HR@10"]

        print(f"Epoch {epoch:02d} | Loss: {train_loss:.4f} | Val HR@10: {val_hr10:.4f}")

        # Save best model
        if val_hr10 > best_val_hr10:
            best_val_hr10 = val_hr10
            best_state = copy.deepcopy(model.state_dict())

    # Load best weights
    model.load_state_dict(best_state)
    return model