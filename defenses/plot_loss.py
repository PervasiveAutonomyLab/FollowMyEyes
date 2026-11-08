import re
import matplotlib.pyplot as plt
import sys

LOGFILE = 'logs/output_latest.txt'  # point this at your training log (logs/output_*.txt)

OUTPUT_TOTAL = 'loss_total.png'
OUTPUT_REG = 'loss_reg.png'
OUTPUT_T = 'loss_t.png'
OUTPUT_TOKEN = 'loss_token.png'

epochs = []
train_token_loss = []
train_reg_loss = []
train_t_loss = []
val_token_loss = []
val_reg_loss = []
val_t_loss = []
poisoned_val_token_loss = []
poisoned_val_reg_loss = []
poisoned_val_t_loss = []

pattern = re.compile(
    r"Epoch: (\d+), Train token loss: ([\d.]+), Train reg loss: ([\d.]+), Train T loss: ([\d.]+), "
    r"Val token loss: ([\d.]+),  Val reg loss: ([\d.]+), Valid T loss: ([\d.]+), "
    r"Poisoned Val token loss: ([\d.]+), Poisoned Val reg loss: ([\d.]+), Poisoned Val T loss: ([\d.]+), "
)

with open(LOGFILE, 'r') as f:
    for line in f:
        m = pattern.search(line)
        if m:
            epochs.append(int(m.group(1)))
            train_token_loss.append(float(m.group(2)))
            train_reg_loss.append(float(m.group(3)))
            train_t_loss.append(float(m.group(4)))
            val_token_loss.append(float(m.group(5)))
            val_reg_loss.append(float(m.group(6)))
            val_t_loss.append(float(m.group(7)))
            poisoned_val_token_loss.append(float(m.group(8)))
            poisoned_val_reg_loss.append(float(m.group(9)))
            poisoned_val_t_loss.append(float(m.group(10)))

train_total_loss = [a + b + c for a, b, c in zip(train_token_loss, train_reg_loss, train_t_loss)]
val_total_loss = [a + b + c for a, b, c in zip(val_token_loss, val_reg_loss, val_t_loss)]
poisoned_val_total_loss = [a + b + c for a, b, c in zip(poisoned_val_token_loss, poisoned_val_reg_loss, poisoned_val_t_loss)]

# Total loss plot
plt.figure(figsize=(8, 6))
plt.plot(epochs, train_total_loss, label='Train Total Loss', color='blue')
plt.plot(epochs, val_total_loss, label='Val Total Loss', color='orange')
plt.plot(epochs, poisoned_val_total_loss, label='Poisoned Val Total Loss', color='red', linestyle=':')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training, Validation, and Poisoned Validation Total Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_TOTAL)
plt.close()

# reg_loss plot
plt.figure(figsize=(8, 6))
plt.plot(epochs, train_reg_loss, label='Train Reg Loss', linestyle='--', color='green')
plt.plot(epochs, val_reg_loss, label='Val Reg Loss', linestyle='-', color='green')
plt.plot(epochs, poisoned_val_reg_loss, label='Poisoned Val Reg Loss', linestyle=':', color='red')
plt.xlabel('Epoch')
plt.ylabel('Reg Loss')
plt.title('Training, Validation, and Poisoned Validation Regression (Reg) Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_REG)
plt.close()

# t_loss plot
plt.figure(figsize=(8, 6))
plt.plot(epochs, train_t_loss, label='Train T Loss', linestyle='--', color='red')
plt.plot(epochs, val_t_loss, label='Val T Loss', linestyle='-', color='red')
plt.plot(epochs, poisoned_val_t_loss, label='Poisoned Val T Loss', linestyle=':', color='purple')
plt.xlabel('Epoch')
plt.ylabel('T Loss')
plt.title('Training, Validation, and Poisoned Validation T (Duration) Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_T)
plt.close()

# token_loss plot
plt.figure(figsize=(8, 6))
plt.plot(epochs, train_token_loss, label='Train Token Loss', linestyle='--', color='blue')
plt.plot(epochs, val_token_loss, label='Val Token Loss', linestyle='-', color='blue')
plt.plot(epochs, poisoned_val_token_loss, label='Poisoned Val Token Loss', linestyle=':', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Token Loss')
plt.title('Training, Validation, and Poisoned Validation Token Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_TOKEN)
plt.close()

print(f"Saved total loss plot to {OUTPUT_TOTAL}")
print(f"Saved reg loss plot to {OUTPUT_REG}")
print(f"Saved t loss plot to {OUTPUT_T}")
print(f"Saved token loss plot to {OUTPUT_TOKEN}") 
