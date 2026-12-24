"""Losses and training loops."""

import torch

from .evaluate import calc_accuracy_loader
from .generate import generate_text_simple, text_to_token_ids, token_ids_to_text


def cal_loss_batch(input_batch,target_batch,model,device):
    input_batch=input_batch.to(device)
    target_batch=target_batch.to(device)

    logits=model(input_batch)
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target_batch.flatten())

    return loss


def cal_loss_loader(data_loader,model,device,num_batches=None):
    if len(data_loader)==0:
        return float('nan')
    elif(num_batches==None):
        num_batches=len(data_loader)
    else:
        num_batches=min(len(data_loader),num_batches)
    loss=0
    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i<num_batches:
            batch_loss=cal_loss_batch(input_batch,target_batch,model,device)
            loss+=batch_loss.item()
        else:
            break
    return loss/num_batches


def evaluate_model(model,train_loader,val_loader,device,eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss=cal_loss_loader(train_loader,model,device,num_batches=eval_iter)
        val_loss=cal_loss_loader(val_loader,model,device,num_batches=eval_iter)
    model.train()
    return train_loss,val_loss


def print_sample_text(model,device,start_context,tokenizer):
    model.eval()
    token_ids=text_to_token_ids(start_context,tokenizer).to(device)
    context_size=model.positional_embedding_lay.weight.shape[0]
    with torch.no_grad():
        token_ids=generate_text_simple(model,token_ids,50,context_size)
    decoded_text=token_ids_to_text(token_ids,tokenizer)
    print(decoded_text.replace('\n',' '))
    model.train()


def train_model_simple(model,train_loader,val_loader,optimizer,device,
                       num_epochs,eval_freq,eval_iter,start_context,tokenizer):
    train_losses,val_losses,track_tokens_seen=[],[],[]
    tokens_seen,global_step=0,-1
    for epoch in range(num_epochs):
        model.train()
        for input_batch,target_batch in train_loader:
            optimizer.zero_grad()
            loss=cal_loss_batch(input_batch,target_batch,model,device)
            loss.backward()
            optimizer.step()
            tokens_seen+=input_batch.numel()
            global_step+=1

            if global_step % eval_freq == 0:
                 train_loss, val_loss = evaluate_model(
                 model, train_loader, val_loader, device, eval_iter)
                 train_losses.append(train_loss)
                 val_losses.append(val_loss)
                 track_tokens_seen.append(tokens_seen)
                 print(f"Ep {epoch+1} (Step {global_step:06d}): "
                 f"Train loss {train_loss:.3f}, "
                 f"Val loss {val_loss:.3f}"
                 )
        print_sample_text(model,device, start_context,tokenizer)
    return train_losses, val_losses, track_tokens_seen


# Calculate cross-entropy loss for a single batch.
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1,:]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


# Calculate the average classification loss over a DataLoader.
def calc_loss_loader(data_loader, model, device, num_batches=None):
     total_loss = 0.
     if len(data_loader) == 0:
         return float("nan")
     elif num_batches is None:
         num_batches = len(data_loader)
     else:
         num_batches = min(num_batches, len(data_loader))
     for i, (input_batch, target_batch) in enumerate(data_loader):
         if i < num_batches:
             loss = calc_loss_batch(
             input_batch, target_batch, model, device
             )
             total_loss += loss.item()
         else:
             break
     return total_loss / num_batches


# Calculate training and validation loss without updating model parameters
def evaluate_classifier(model, train_loader, val_loader, device, eval_iter):
     model.eval()
     with torch.no_grad():
         train_loss = calc_loss_loader(
         train_loader, model, device, num_batches=eval_iter
         )
         val_loss = calc_loss_loader(
         val_loader, model, device, num_batches=eval_iter
         )
     model.train()
     return train_loss, val_loss


def train_classifier_simple(
 model, train_loader, val_loader, optimizer, device,
 num_epochs, eval_freq, eval_iter):
     # The weights of the epoch with the lowest validation loss are restored at the end
     best_val_loss, best_epoch, best_state = float("inf"), 0, None
     train_losses, val_losses, train_accs, val_accs = [], [], [], []
     examples_seen, global_step = 0, -1
     for epoch in range(num_epochs):
         model.train()
         for input_batch, target_batch in train_loader:
             optimizer.zero_grad()
             loss = calc_loss_batch(
             input_batch, target_batch, model, device
             )
             loss.backward()
             optimizer.step()
             examples_seen += input_batch.shape[0]
             global_step += 1
        
             if global_step % eval_freq == 0:
                 train_loss, val_loss = evaluate_classifier(
                 model, train_loader, val_loader, device, eval_iter)
                 train_losses.append(train_loss)
                 val_losses.append(val_loss)
                 print(f"Ep {epoch+1} (Step {global_step:06d}): "
                 f"Train loss {train_loss:.3f}, "
                 f"Val loss {val_loss:.3f}"
                 )
            
         train_accuracy = calc_accuracy_loader(
         model, train_loader,num_batches=eval_iter,device=device
         )
         val_accuracy = calc_accuracy_loader(
          model,val_loader, num_batches=eval_iter,device=device
         )
         print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
         print(f"Validation accuracy: {val_accuracy*100:.2f}%")
         train_accs.append(train_accuracy)
         val_accs.append(val_accuracy)

         model.eval()
         with torch.no_grad():
             epoch_val_loss = calc_loss_loader(val_loader, model, device)
         if epoch_val_loss < best_val_loss:
             best_val_loss, best_epoch = epoch_val_loss, epoch + 1
             best_state = {name: value.detach().cpu().clone()
                           for name, value in model.state_dict().items()}
     model.load_state_dict(best_state)
     model.best_epoch = best_epoch
     print(f"Restored epoch {best_epoch} (validation loss {best_val_loss:.3f})")
     return train_losses, val_losses, train_accs, val_accs, examples_seen
