import torch

def train_epoch(model, dataloader, criterion, optimizer, device, is_band2cleanformer=False):
    """
    Train for one epoch.
    """
    model.train()
    running_loss = 0.0
    
    for batch_idx, batch_data in enumerate(dataloader):
        if is_band2cleanformer:
            noisy_eeg, clean_eeg, bands_eeg = batch_data
            inputs = bands_eeg.to(device)
        else:
            noisy_eeg, clean_eeg = batch_data[:2]
            inputs = noisy_eeg.to(device)
            
        targets = clean_eeg.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    return running_loss / len(dataloader)

def val_epoch(model, dataloader, criterion, device, is_band2cleanformer=False):
    """
    Validate for one epoch.
    """
    model.eval()
    running_loss = 0.0
    
    with torch.no_grad():
        for batch_data in dataloader:
            if is_band2cleanformer:
                noisy_eeg, clean_eeg, bands_eeg = batch_data
                inputs = bands_eeg.to(device)
            else:
                noisy_eeg, clean_eeg = batch_data[:2]
                inputs = noisy_eeg.to(device)
                
            targets = clean_eeg.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            
    return running_loss / len(dataloader)
